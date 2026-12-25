"""Weather loading, heatwave event selection and plane-of-array irradiance."""
import os
import numpy as np
import pandas as pd

FILES = {'Riyadh':'open-meteo-24.71N46.69E634m.csv','Amman':'open-meteo-31.95N35.89E866m.csv','Belfast':'open-meteo-54.59N5.85W13m.csv'}
LOC = {'Riyadh':dict(lat=24.71,lon=46.69,utc=3,alb=0.3),'Amman':dict(lat=31.95,lon=35.89,utc=3,alb=0.25),'Belfast':dict(lat=54.59,lon=-5.85,utc=1,alb=0.2)}
def load_weather(wx_dir):
    W = {}
    for c,f in FILES.items():
        df = pd.read_csv(os.path.join(wx_dir, f), skiprows=3)
        df.columns=['time','T','RH','GHI','DNI','DHI','wind','cloud']; df['time']=pd.to_datetime(df['time'])
        W[c]=df.set_index('time')
    return W
def find_events(W):
    ev=[]
    for c,df in W.items():
        dmax=df['T'].resample('D').max()
        for y in range(2019,2026):
            s=dmax[str(y)]; r=s.rolling(5).mean(); end=r.idxmax(); start=end-pd.Timedelta(days=4)
            ev.append(dict(city=c,year=y,start=start,mean_tmax=round(r.max(),1),peak=round(s[start:end].max(),1)))
    return pd.DataFrame(ev)
def solar_pos(times, lat, lon):
    doy = times.dayofyear.values; hr = times.hour.values + times.minute.values/60
    g = 2*np.pi/365*(doy-1+(hr-12)/24)
    eqt = 229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
    dec = 0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
    tst = hr*60 + eqt + 4*lon; ha = np.radians(tst/4 - 180); la = np.radians(lat)
    cz = np.clip(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(ha),-1,1); zen = np.arccos(cz)
    az = np.arctan2(np.sin(ha), np.cos(ha)*np.sin(la)-np.tan(dec)*np.cos(la)) + np.pi
    return zen, az
def poa(df, lat, lon, alb):
    t = df.index - pd.Timedelta(minutes=30); zen, az = solar_pos(t, lat, lon); up = np.cos(zen) > 0.01
    out = {'H': df['GHI'].values.astype(float)}
    for name, azs in [('N',0),('E',90),('S',180),('W',270)]:
        ct = np.sin(zen)*np.cos(az-np.radians(azs))
        out[name] = np.where(up, df['DNI'].values*np.clip(ct,0,None), 0) + df['DHI'].values*0.5 + df['GHI'].values*alb*0.5
    return pd.DataFrame(out, index=df.index)
