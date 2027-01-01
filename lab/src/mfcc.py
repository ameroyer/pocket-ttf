import numpy as np
HOP=120;SR=24000
mel=lambda f:2595*np.log10(1+f/700);pts=700*(10**(np.linspace(mel(60),mel(8000),28)/2595)-1);fr=np.fft.rfftfreq(1024,1/SR)
FB=np.array([np.clip(np.minimum((fr-a)/(b-a),(c-fr)/(c-b)),0,None) for a,b,c in zip(pts,pts[1:],pts[2:])]);D=np.cos(np.pi*np.arange(13)[:,None]*(np.arange(26)+.5)/26)
def feat(y):
    n=len(y)//HOP;z=np.pad(y,(240,1024));X=np.stack([z[i*HOP:i*HOP+600]*np.hanning(600) for i in range(n)]);m=np.log(np.abs(np.fft.rfft(X,1024))**2@FB.T+1e-5)@D.T
    d=np.gradient(m,axis=0);return np.hstack([m,np.convolve(np.ones(1),1)*0+d*2])
