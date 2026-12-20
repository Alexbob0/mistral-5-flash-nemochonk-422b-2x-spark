"""Small exact-answer checks, distinct from greedy hash comparisons and distributional KL."""
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request,urlopen
from bench_suite import metrics, health
base='http://127.0.0.1:8888'
tasks=[
    ('sort','Trie dans l’ordre croissant ces nombres en conservant les doublons. 4, -2, 0, 4, 17, -8, 3.',[-8,-2,0,3,4,4,17]),
    ('squares','Donne les carrés des dix premiers entiers positifs en commençant par 1.',[i*i for i in range(1,11)]),
    ('filter','Garde seulement les nombres pairs dans cet ordre. 5, 6, 9, 14, 22, 3, 0, -4.',[6,14,22,0,-4]),
    ('extract','Extrais les codes produit dans leur ordre d’apparition. Produit AB-03, quantité 11. Produit ZE-95, quantité 4. Produit BK-32, quantité 8.',['AB-03','ZE-95','BK-32']),
    ('calendar','Donne les trois mois qui suivent novembre, en français et en minuscules.',['décembre','janvier','février']),
    ('python','What list does Python produce with [x * 3 for x in range(8) if x % 2 == 1] ?',[3,9,15,21]),
    ('slice','Return the Python result of list(range(12))[9:1:-2].',[9,7,5,3]),
    ('strings','Convert these strings to lowercase without reordering. SUN, Tree, ALPHA, bETA, Sky.',['sun','tree','alpha','beta','sky']),
    ('units','Convert the following hours to minutes in order. 1, 2, 3, 5, 7, 9.',[60,120,180,300,420,540]),
    ('italian','Scrivi in ordine i primi cinque giorni della settimana, iniziando da lunedì, in italiano e in minuscolo.',['lunedì','martedì','mercoledì','giovedì','venerdì']),
    ('spanish','Escribe en español, en minúsculas, los colores de la bandera de Francia de izquierda a derecha con el asta a la izquierda.',['azul','blanco','rojo']),
    ('reverse','Reverse this list exactly. ["plum","fern","moon","tree","owl"].',['owl','tree','moon','fern','plum']),
]
def run(prompt,option):
    body=dict(model='dgx-spark',messages=[dict(role='user',content=prompt+'\nReturn only a JSON array, without markdown.')],
              temperature=0,enable_thinking=False,tf_m5_speed_policy=option,max_tokens=64)
    req=Request(base+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urlopen(req,timeout=90) as result:
        response=json.load(result)
    return response['choices'][0]['message']['content']
def grade(text,expected):
    try:
        answer=json.loads(text)
    except ValueError:
        return False
    return type(answer) is list and len(answer)==len(expected) and all(type(x)==type(y) and x==y for x,y in zip(answer,expected))
def main():
    rows=[]
    for i,(name,prompt,expected) in enumerate(tasks):
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            h=health(base)
            if h['requests_running'] or h['requests_waiting']:
                time.sleep(2)
                continue
            before=metrics(base)
            data={}
            for opt in [bool(i%2),not bool(i%2)]:
                h=health(base)
                if h['requests_running'] or h['requests_waiting']: break
                data[opt]=run(prompt,opt)
            after=metrics(base)
            if len(data)!=2 or after['requests_started_total']-before['requests_started_total']!=2: continue
            record=dict(name=name,equal=data[0]==data[1],off=grade(data[0],expected),on=grade(data[1],expected),
                        active=after['mtp_speed_rounds_total']-before['mtp_speed_rounds_total'],
                        hashes=[hashlib.sha256(data[opt].encode()).hexdigest() for opt in (False,True)])
            print(name,record['equal'],record['off'],record['on'],flush=True)
            rows.append(record)
            Path('quality.json').write_text(json.dumps(rows,indent=2)+'\n')
            break
        else: sys.exit(75)
if __name__=='__main__': main()
