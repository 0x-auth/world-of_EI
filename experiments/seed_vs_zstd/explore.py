# EXPLORATORY, not pre-registered: plain adaptive unigram (no context), with and without the train months
exec(open('run.py').read().split('# ---- zstd ----')[0])
def uni(data, U, score):
    b=0.0
    for s in data:
        for ids in s:
            p=(U+0.5)/(U.sum()+0.5*V)
            if score: b+=setbits(p,ids)
            U[ids]+=1
    return b
U=np.zeros(V); uni(TR,U,False); ut=uni(TE,U,True); un=uni(TE,np.zeros(V),True)
print({'unigram_trained':round(ut),'unigram_newborn':round(un),'per_msg':(round(ut/ntest,2),round(un/ntest,2))})
