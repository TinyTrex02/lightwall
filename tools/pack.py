# builds assets/*.webp from the Poly Haven originals (see README credits). usage: pack.py <raw dir> <assets dir>
import sys,numpy as np
from hdr import load
from PIL import Image
from concurrent.futures import ThreadPoolExecutor as P
raw,out=sys.argv[1:3];SUNU=(np.arctan2(-.78,.62)/(2*np.pi)+.5)
def sky(k,name,az):
    a=load(f'{raw}/{k}.hdr');h,w,_=a.shape
    a=np.roll(a,int(round((SUNU-az/360)*w)),1)
    # horizon colour as a short Fourier series, so haze always matches the photo behind it
    band=a[int(h*(90-7)/180):int(h*(90-1)/180)].mean(0);t=(np.arange(w)/w-.5)*2*np.pi
    B=[np.ones(w)]+[f(n*t) for n in range(1,5) for f in(np.cos,np.sin)];M=np.stack(B,1);c=np.linalg.lstsq(M,np.log(band+.02),rcond=None)[0]
    print(name,'FIT',[[round(float(v),3) for v in r] for r in c],'err',np.abs(np.exp(M@c)-band-.02).mean(0))
    t=a[:h//2];y=(t/(1+t))**(1/2.2)*255+np.random.default_rng(1).random(t.shape)-.5
    Image.fromarray(np.clip(y+.5,0,255).astype(np.uint8)).save(f'{out}/{name}.webp',quality=96,method=6)
def mat(k,name):
    o=lambda m,c:np.asarray(Image.open(f'{raw}/{k}_{m}.jpg').convert(c))
    Image.fromarray(o('Diffuse','RGB')).save(f'{out}/{name}.webp',quality=90,method=6)
    n=o('nor_gl','RGB').copy();n[...,2]=o('Rough','L');Image.fromarray(n).save(f'{out}/{name}_n.webp',quality=93,method=6)
    d=o('Diffuse','RGB').astype(float)/255;print(name,'mean linear',np.round((d**2.2).mean((0,1)),3),'rough',round(float(n[...,2].mean()/255),2))
J=[(sky,'belfast_sunset_puresky','sky_coast',217.7),(sky,'qwantani_dusk_2_puresky','sky_arena',217.35)]+[(mat,a,b) for a,b in(('clean_asphalt','asphalt'),('granite_tile_04','granite'),('concrete_wall_008','concrete'),('marble_cliff_01','cliff'),('fabric_leather_02','leather'))]
list(P(4).map(lambda j:j[0](*j[1:]),J))
