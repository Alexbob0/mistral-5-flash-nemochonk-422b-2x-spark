// Minimal zero-dependency read-only Linux /dev/fuse client over private IB TCP link.
// Compile: zig cc -O2 -o roib_fuse roib_fuse.c
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/fuse.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#define MAX_FILES 512
#define RA_SIZE (4 * 1024 * 1024)
#define FUSE_BUF_SZ (256 * 1024)

typedef struct {
    char name[256];
    uint64_t size;
} FileEnt;

static FileEnt g_files[MAX_FILES];
static uint32_t g_nfiles = 0;
static int g_sock = -1;
static volatile sig_atomic_t g_stop = 0;

// Simple 4 MiB sequential read-ahead buffer for the last accessed file.
static uint32_t g_ra_idx = UINT32_MAX;
static uint64_t g_ra_off = 0;
static uint32_t g_ra_len = 0;
static uint8_t *g_ra_buf = NULL;

static void on_sig(int sig) { (void)sig; g_stop = 1; }

static int send_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static int recv_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) return -1;
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int fetch_list(void) {
    uint8_t op = 1;
    if (send_all(g_sock, &op, 1) < 0) return -1;
    uint32_t cnt = 0;
    if (recv_all(g_sock, &cnt, 4) < 0) return -1;
    if (cnt > MAX_FILES) cnt = MAX_FILES;
    g_nfiles = cnt;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint16_t nlen = 0;
        uint64_t fsz = 0;
        if (recv_all(g_sock, &nlen, 2) < 0) return -1;
        if (recv_all(g_sock, &fsz, 8) < 0) return -1;
        if (nlen >= sizeof(g_files[i].name)) return -1;
        if (recv_all(g_sock, g_files[i].name, nlen) < 0) return -1;
        g_files[i].name[nlen] = '\0';
        g_files[i].size = fsz;
    }
    return 0;
}

static ssize_t remote_pread(uint32_t idx, uint64_t off, uint32_t len, uint8_t *dst) {
    if (idx >= g_nfiles) return -ENOENT;
    uint64_t fsz = g_files[idx].size;
    if (off >= fsz) return 0;
    if (off + len > fsz) len = (uint32_t)(fsz - off);
    if (len == 0) return 0;

    // Serve from 4 MiB read-ahead cache when covered!
    if (g_ra_idx == idx && off >= g_ra_off && off + len <= g_ra_off + g_ra_len) {
        memcpy(dst, g_ra_buf + (off - g_ra_off), len);
        return (ssize_t)len;
    }

    uint32_t req_len = (len < RA_SIZE) ? RA_SIZE : len;
    if (off + req_len > fsz) req_len = (uint32_t)(fsz - off);
    if (req_len > RA_SIZE) req_len = len; // direct read if > RA_SIZE

    uint8_t req[17];
    req[0] = 2;
    memcpy(req + 1, &idx, 4);
    memcpy(req + 5, &off, 8);
    memcpy(req + 13, &req_len, 4);
    if (send_all(g_sock, req, sizeof(req)) < 0) return -EIO;

    uint32_t got = 0;
    if (recv_all(g_sock, &got, 4) < 0) return -EIO;
    if (req_len <= RA_SIZE) {
        if (got > 0 && recv_all(g_sock, g_ra_buf, got) < 0) return -EIO;
        g_ra_idx = idx;
        g_ra_off = off;
        g_ra_len = got;
        uint32_t copy_n = (got < len) ? got : len;
        memcpy(dst, g_ra_buf, copy_n);
        return (ssize_t)copy_n;
    } else {
        if (got > 0 && recv_all(g_sock, dst, got) < 0) return -EIO;
        return (ssize_t)got;
    }
}

static void fill_attr(struct fuse_attr *a, uint64_t ino) {
    memset(a, 0, sizeof(*a));
    a->ino = ino;
    if (ino == 1) {
        a->mode = S_IFDIR | 0555;
        a->nlink = 2;
    } else {
        uint32_t idx = (uint32_t)(ino - 2);
        a->mode = S_IFREG | 0444;
        a->nlink = 1;
        a->size = g_files[idx].size;
        a->blocks = (a->size + 511) / 512;
        a->blksize = 131072;
    }
}

static void reply(int ffd, uint64_t unique, int32_t err, const void *payload, size_t plen) {
    uint8_t hdr_buf[sizeof(struct fuse_out_header)];
    struct fuse_out_header *oh = (struct fuse_out_header *)hdr_buf;
    oh->len = (uint32_t)(sizeof(*oh) + plen);
    oh->error = err;
    oh->unique = unique;
    struct iovec iov[2] = {
        { hdr_buf, sizeof(*oh) },
        { (void *)payload, plen },
    };
    ssize_t unused = writev(ffd, iov, plen ? 2 : 1);
    (void)unused;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <host> <port> <mountpoint>\n", argv[0]);
        return 1;
    }
    const char *host = argv[1];
    int port = atoi(argv[2]);
    const char *mp = argv[3];

    g_ra_buf = (uint8_t *)malloc(RA_SIZE);
    if (!g_ra_buf) return 1;

    g_sock = socket(AF_INET, SOCK_STREAM, 0);
    if (g_sock < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(g_sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int rcv = 4 << 20;
    setsockopt(g_sock, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host, &sa.sin_addr);
    if (connect(g_sock, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("connect");
        return 1;
    }
    if (fetch_list() < 0) {
        fprintf(stderr, "fetch_list failed\n");
        return 1;
    }

    mkdir(mp, 0755);
    int ffd = open("/dev/fuse", O_RDWR);
    if (ffd < 0) { perror("open /dev/fuse"); return 1; }
    char opts[256];
    snprintf(opts, sizeof(opts), "fd=%d,rootmode=40555,user_id=0,group_id=0,max_read=131072", ffd);
    if (mount("roib", mp, "fuse.roib", MS_RDONLY | MS_NOSUID | MS_NODEV, opts) < 0) {
        perror("mount fuse");
        return 1;
    }
    fprintf(stderr, "roib_fuse mounted %s (%u files from %s:%d)\n", mp, g_nfiles, host, port);
    fflush(stderr);

    struct sigaction sact;
    memset(&sact, 0, sizeof(sact));
    sact.sa_handler = on_sig;
    sigaction(SIGINT, &sact, NULL);
    sigaction(SIGTERM, &sact, NULL);

    uint8_t *in_buf = (uint8_t *)malloc(FUSE_BUF_SZ);
    uint8_t *out_buf = (uint8_t *)malloc(FUSE_BUF_SZ);

    while (!g_stop) {
        ssize_t n = read(ffd, in_buf, FUSE_BUF_SZ);
        if (n < (ssize_t)sizeof(struct fuse_in_header)) {
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && errno == ENODEV) break;
            continue;
        }
        struct fuse_in_header *ih = (struct fuse_in_header *)in_buf;
        const uint8_t *arg = in_buf + sizeof(*ih);

        switch (ih->opcode) {
        case FUSE_INIT: {
            struct fuse_init_out o;
            memset(&o, 0, sizeof(o));
            o.major = FUSE_KERNEL_VERSION;
            o.minor = FUSE_KERNEL_MINOR_VERSION;
            o.max_readahead = 131072;
            o.max_write = 4096;
            reply(ffd, ih->unique, 0, &o, sizeof(o));
            break;
        }
        case FUSE_GETATTR: {
            if (ih->nodeid == 1 || (ih->nodeid >= 2 && ih->nodeid - 2 < g_nfiles)) {
                struct fuse_attr_out o;
                memset(&o, 0, sizeof(o));
                o.attr_valid = 60;
                fill_attr(&o.attr, ih->nodeid);
                reply(ffd, ih->unique, 0, &o, sizeof(o));
            } else {
                reply(ffd, ih->unique, -ENOENT, NULL, 0);
            }
            break;
        }
        case FUSE_LOOKUP: {
            const char *name = (const char *)arg;
            uint64_t found = 0;
            if (ih->nodeid == 1) {
                for (uint32_t i = 0; i < g_nfiles; ++i) {
                    if (strcmp(g_files[i].name, name) == 0) {
                        found = (uint64_t)i + 2;
                        break;
                    }
                }
            }
            if (found) {
                struct fuse_entry_out o;
                memset(&o, 0, sizeof(o));
                o.nodeid = found;
                o.generation = 1;
                o.entry_valid = 60;
                o.attr_valid = 60;
                fill_attr(&o.attr, found);
                reply(ffd, ih->unique, 0, &o, sizeof(o));
            } else {
                reply(ffd, ih->unique, -ENOENT, NULL, 0);
            }
            break;
        }
        case FUSE_OPENDIR:
        case FUSE_OPEN: {
            struct fuse_open_out o;
            memset(&o, 0, sizeof(o));
            o.fh = ih->nodeid;
            o.open_flags = FOPEN_KEEP_CACHE;
            reply(ffd, ih->unique, 0, &o, sizeof(o));
            break;
        }
        case FUSE_RELEASEDIR:
        case FUSE_RELEASE:
        case FUSE_FLUSH:
        case FUSE_DESTROY:
            reply(ffd, ih->unique, 0, NULL, 0);
            if (ih->opcode == FUSE_DESTROY) g_stop = 1;
            break;
        case FUSE_FORGET:
        case FUSE_BATCH_FORGET:
            break;
        case FUSE_READDIR: {
            const struct fuse_read_in *ri = (const struct fuse_read_in *)arg;
            size_t cap = ri->size < FUSE_BUF_SZ ? ri->size : FUSE_BUF_SZ;
            size_t pos = 0;
            uint64_t off = ri->offset;
            for (uint64_t idx = off; idx < (uint64_t)g_nfiles + 2; ++idx) {
                const char *nm = (idx == 0) ? "." : (idx == 1) ? ".." : g_files[idx - 2].name;
                uint64_t ino = (idx < 2) ? 1 : idx;
                uint32_t typ = (idx < 2) ? DT_DIR : DT_REG;
                uint32_t nlen = (uint32_t)strlen(nm);
                size_t entsz = FUSE_DIRENT_ALIGN(FUSE_NAME_OFFSET + nlen);
                if (pos + entsz > cap) break;
                struct fuse_dirent *de = (struct fuse_dirent *)(out_buf + pos);
                de->ino = ino;
                de->off = idx + 1;
                de->namelen = nlen;
                de->type = typ;
                memcpy(de->name, nm, nlen);
                if (entsz > FUSE_NAME_OFFSET + nlen) {
                    memset(out_buf + pos + FUSE_NAME_OFFSET + nlen, 0, entsz - (FUSE_NAME_OFFSET + nlen));
                }
                pos += entsz;
            }
            reply(ffd, ih->unique, 0, out_buf, pos);
            break;
        }
        case FUSE_READ: {
            const struct fuse_read_in *ri = (const struct fuse_read_in *)arg;
            if (ih->nodeid < 2 || ih->nodeid - 2 >= g_nfiles) {
                reply(ffd, ih->unique, -ENOENT, NULL, 0);
                break;
            }
            uint32_t sz = ri->size < FUSE_BUF_SZ ? ri->size : FUSE_BUF_SZ;
            ssize_t got = remote_pread((uint32_t)(ih->nodeid - 2), ri->offset, sz, out_buf);
            if (got < 0) reply(ffd, ih->unique, (int32_t)got, NULL, 0);
            else reply(ffd, ih->unique, 0, out_buf, (size_t)got);
            break;
        }
        case FUSE_STATFS: {
            struct fuse_statfs_out o;
            memset(&o, 0, sizeof(o));
            o.st.bsize = 131072;
            o.st.frsize = 131072;
            o.st.namelen = 255;
            reply(ffd, ih->unique, 0, &o, sizeof(o));
            break;
        }
        default:
            reply(ffd, ih->unique, -ENOSYS, NULL, 0);
            break;
        }
    }

    umount2(mp, MNT_DETACH);
    close(ffd);
    close(g_sock);
    free(in_buf);
    free(out_buf);
    free(g_ra_buf);
    return 0;
}
