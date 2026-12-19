"""Compare executable sections of local ELF64 build products, including CUDA cubins."""
from pathlib import Path
import struct,hashlib,sys
def code(f):
 data=Path(f).read_bytes()
 assert data[:6]==b'\x7fELF\2\1'
 pos,=struct.unpack_from('<Q',data,40)
 step,count,strings=struct.unpack_from('<HHH',data,58)
 sections=[struct.unpack_from('<IIQQQQIIQQ',data,pos+i*step) for i in range(count)]
 start=sections[strings][4]
 def name(o):return data[start+o:].split(b'\0',1)[0].decode()
 chunks={name(i):hashlib.sha256(data[off:off+n]).hexdigest() for i,_,flags,_,off,n,*_ in sections if flags&4 and n}
 assert chunks
 return chunks
for f in ['AllOpt.cubin','mistral5-server-tp2.dual','roib_fuse']:
 a,b=[code(Path(d)/f) for d in sys.argv[1:]]
 changes=[k for k in sorted(a.keys()|b.keys()) if a.get(k)!=b.get(k)]
 print(f,len(a),len(b),'different',len(changes),changes[:5])
