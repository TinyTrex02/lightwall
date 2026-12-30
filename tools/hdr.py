import numpy as np
def load(p):
    b=open(p,'rb').read();i=b.index(b'\n\n')+2;j=b.index(b'\n',i);t=b[i:j].split();h,w=int(t[1]),int(t[3]);d=np.frombuffer(b,np.uint8)[j+1:];o=np.zeros((h,4,w),np.uint8);k=0
    for y in range(h):
        k+=4
        for c in range(4):
            x=0
            while x<w:
                n=int(d[k]);k+=1
                if n>128: o[y,c,x:x+n-128]=d[k];k+=1;x+=n-128
                else: o[y,c,x:x+n]=d[k:k+n];k+=n;x+=n
    o=o.transpose(0,2,1).astype(np.float32);return o[...,:3]*np.ldexp(1.,o[...,3].astype(int)-136)[...,None]
