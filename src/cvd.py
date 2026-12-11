import sys,itertools
def lin(c): c/=255; return c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4
def rgb(h): h=h.lstrip('#'); return [int(h[i:i+2],16) for i in (0,2,4)]
def lum(h): r,g,b=[lin(c) for c in rgb(h)]; return .2126*r+.7152*g+.0722*b
def contrast(a,b): la,lb=sorted([lum(a),lum(b)],reverse=True); return (la+.05)/(lb+.05)
M={'normal':[[1,0,0],[0,1,0],[0,0,1]],
'deut':[[0.367322,0.860646,-0.227968],[0.280085,0.672501,0.047413],[-0.011820,0.042940,0.968881]],
'prot':[[0.152286,1.052583,-0.204868],[0.114503,0.786281,0.099216],[-0.003882,-0.048116,1.051998]],
'trit':[[1.255528,-0.076749,-0.178779],[-0.078411,0.930809,0.147602],[0.004733,0.691367,0.303900]]}
def oklab(l3):
    r,g,b=[min(1,max(0,x)) for x in l3]
    l=0.4122214708*r+0.5363325363*g+0.0514459929*b; m=0.2119034982*r+0.6806995451*g+0.1073969566*b; s=0.0883024619*r+0.2817188376*g+0.6299787005*b
    l,m,s=l**(1/3),m**(1/3),s**(1/3)
    return [0.2104542553*l+0.7936177850*m-0.0040720468*s,1.9779984951*l-2.4285922050*m+0.4505937099*s,0.0259040371*l+0.7827717662*m-0.8086757660*s]
def sim(h,k): v=[lin(c) for c in rgb(h)]; return oklab([sum(M[k][i][j]*v[j] for j in range(3)) for i in range(3)])
def de(a,b,k): x,y=sim(a,k),sim(b,k); return 100*sum((p-q)**2 for p,q in zip(x,y))**.5
def report(name,hues,surfaces):
    print(name,hues)
    for s in surfaces: print('  contrast on',s,[round(contrast(h,s),2) for h in hues])
    for k in M: print('  ',k,'worst dE',round(min(de(a,b,k) for a,b in itertools.combinations(hues,2)),1),[round(de(a,b,k),1) for a,b in itertools.combinations(hues,2)])
if __name__=='__main__':
    report('old',['#4a94f0','#e0a030','#d6589a'],['#131519'])
    report('dark apple',['#0a84ff','#ff9f0a','#ff375f'],['#1c1c1e','#2c2c2e'])
    report('dark v2',['#409cff','#ffb340','#ff6482'],['#1c1c1e','#2c2c2e'])
    report('light apple',['#007aff','#ff9500','#ff2d55'],['#ffffff','#f2f2f7'])
    report('light v2',['#0071e3','#b25000','#d30f45'],['#ffffff','#f2f2f7'])
    report('light v3',['#0071e3','#a05a00','#e0245e'],['#ffffff','#f2f2f7'])
    report('light v4',['#0a6fe0','#b86a00','#d6336c'],['#ffffff','#f2f2f7'])
    for n_,fg,bg in [('L label2','#6e6e73','#ffffff'),('L label2 on bg','#6e6e73','#f2f2f7'),('L label3','#8e8e93','#ffffff'),('D label2','#98989d','#1c1c1e'),('D label3','#7c7c80','#1c1c1e'),('D label2 on bg','#98989d','#000000'),('D label2 on card2','#98989d','#2c2c2e'),('L tint','#0071e3','#ffffff'),('D tint','#0a84ff','#1c1c1e')]:
        print(n_,round(contrast(fg,bg),2))
