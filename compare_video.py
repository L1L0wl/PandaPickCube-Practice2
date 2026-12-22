"""Compose synchronized seed 45 clips from the five measured runs. Requires ffmpeg and fonts-dejavu-core."""
from pathlib import Path
import json, subprocess
from series import EXPS,ROOT
titles=['Базовая модель','500 итераций','Вес цели 40','Вес позы 30','Вес цели 4']
fg='0xEDF6FE'
dim='0xB4CBDE'
mint='0x72F4CF'
orange='0xFFBA8E'
font='/usr/share/fonts/truetype/dejavu/DejaVuSans'
def label(text,x,y,size,col=fg,bold=False):
    return f"drawtext=fontfile={font}{'-Bold' if bold else ''}.ttf:text='{text}':x={x}:y={y}:fontsize={size}:fontcolor={col}"
def dec(val):
    return str(f"{val:.2f}").replace('.',',')
cmd=['ffmpeg','-v','error','-nostdin','-n','-filter_complex_threads','2']
filters=[]
for i,name in enumerate(EXPS):
    cmd+=['-i',str(ROOT/'results'/name/'episodes.mp4')]
    filters.append(f'[{i}:v]trim=start_frame=228:end_frame=304,setpts=3*(PTS-STARTPTS),fps=25,scale=560:420:flags=lanczos,tpad=stop_mode=clone:stop_duration=4[cam{i}]')
filters.append('color=c=0x0B1D30:s=1800x1080:r=25:d=12[base]')
overlays=[
  label('PandaPickCube',30,21,41,fg,True),
  label('Один старт и пять политик PPO',430,28,31,dim),
  label('СТАРТ 45     /     ЗАМЕДЛЕНИЕ В 3 РАЗА',1242,34,22,mint,True),
  'drawbox=x=30:y=83:w=1740:h=2:c=0x28415A:t=fill']
for i,(name,title) in enumerate(zip(EXPS,titles)):
    folder=ROOT/'results'/name
    ev=json.loads((folder/'motion.json').read_text())['episodes']
    assert all(x['steps']==150 and x['matched'] for x in ev) and ev[3]['seed']==45
    success=ev[3]['success']
    error=dec(ev[3]['final_error_m']*100)
    x=30+590*(i%3)
    y=100+(i//3)*486
    prev='base' if i==0 else f'v{i-1}'
    filters.append(f'[{prev}][cam{i}]overlay=x={x}:y={y+40}:eof_action=repeat[v{i}]')
    overlays += [
       label(title,x,y+3,26,fg,True),
       label(error+' см',x+410,y+3,26,mint if success else orange,True),
       f'drawbox=x={x}:y={y+40}:w=560:h=4:c={mint if success else orange}:t=fill']
overlays += [
  'drawbox=x=1210:y=626:w=560:h=420:c=0x14324E:t=fill',
  label('Условие успеха',1240,667,26,dim,True),
  label('Меньше 5 см',1240,714,46,mint,True),
  label('между центром куба и целью',1240,782,24,fg),
  label('в конце эпизода.',1240,818,24,fg),
  'drawbox=x=1240:y=889:w=494:h=2:c=0x42627C:t=fill',
  label('Числа над видео показывают',1240,919,24,dim),
  label('конечную ошибку на этом старте.',1240,958,24,dim)]
filters.append('[v4]'+','.join(overlays)+'[out]')
(ROOT/'figures').mkdir(exist_ok=True)
cmd+=['-filter_complex',';'.join(filters),'-map','[out]','-frames:v','300','-c:v','libx264','-threads','3',
      '-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(ROOT/'figures'/'seed45.mp4')]
subprocess.run(cmd,check=True)
