#!/usr/bin/env python3
"""SM19 Big Bang-style hot-plasma blast animation.

This is a cinematic visualization of a rapidly expanding, turbulent hot-plasma
field. It is NOT a literal explosion from a central point in standard cosmology,
not a radiation-hydrodynamics solver, and not observational footage. The motion
is generated frame-by-frame from evolving analytic fields and advected tracers;
no single sphere is scaled up/down to create the blast.

Dependencies: numpy, Pillow, imageio, imageio-ffmpeg
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont, ImageFilter

C = 299_792_458.0
T_CMB = 2.7255

def load_font(size: int, bold=False):
    candidates = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',
    ]
    for p in candidates:
        try: return ImageFont.truetype(p, size=size)
        except OSError: pass
    return ImageFont.load_default()

def color_grade(intensity, temp):
    """False-colour emission grade: hot white-blue through amber/red."""
    raw = np.clip(intensity, 0, 2.5)
    I = 1.0 - np.exp(-1.75*raw)  # display transfer keeps diffuse plasma visible
    t = np.clip(temp, 0, 1)
    # Three smooth colour bands; values are display mapping, not spectra.
    cold = np.stack((0.10 + 0.12*t, 0.22 + 0.42*t, 0.62 + 0.34*t), axis=-1)
    warm = np.stack((0.95 + 0.05*t, 0.20 + 0.42*t, 0.035 + 0.10*t), axis=-1)
    mix = np.clip((0.60 - t) * 2.2 + 0.5, 0, 1)[..., None]
    rgb = cold * (1-mix) + warm * mix
    # Brightest zones approach white-hot.
    white = np.clip((I - 0.85) / 0.65, 0, 1)[..., None]
    rgb = rgb * (1-white) + np.ones_like(rgb) * white
    return np.clip(rgb * np.clip(I, 0, 1.35)[..., None], 0, 1)

def make_particle_population(n, seed):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2*np.pi, n)
    z = rng.uniform(-1, 1, n)
    xy = np.sqrt(1-z*z)
    dirs = np.column_stack((xy*np.cos(phi), z, xy*np.sin(phi))).astype(np.float32)
    speed = rng.lognormal(mean=0.0, sigma=0.28, size=n).astype(np.float32)
    speed = np.clip(speed, 0.45, 1.9)
    # Small launch offsets stop all tracers from looking like one point.
    launch = rng.normal(0, 0.012, (n,3)).astype(np.float32)
    color_choice = rng.choice(4, n, p=[.35,.30,.22,.13])
    colors = np.array([[1.0,.88,.66],[.48,.78,1.0],[1.0,.38,.13],[.78,.56,1.0]], np.float32)[color_choice]
    return dirs, speed, launch, colors

def render(output, preview, report, width=1280, height=720, fps=24,
           duration=8.0, particles=7000, seed=19019):
    if width < 640 or height < 360 or fps < 12 or duration < 4:
        raise ValueError('Use width>=640, height>=360, fps>=12, duration>=4 seconds.')
    started = time.perf_counter()
    # Render on a 2x smaller canvas, then high-quality upscale to final output.
    rw, rh = width//3, height//3
    rw += rw % 2; rh += rh % 2
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    X = (xx-rw*.5)/(rh*.5)
    Y = (yy-rh*.5)/(rh*.5)
    R = np.sqrt(X*X + Y*Y)
    TH = np.arctan2(Y, X)
    rng = np.random.default_rng(seed)
    dirs, speeds, launch, pcols = make_particle_population(particles, seed+71)
    # Fixed turbulent seeds; advection changes the sampled coordinates over time.
    noise = []
    for h0,w0 in [(14,22),(27,43),(53,86),(107,171)]:
        a = rng.random((h0,w0), dtype=np.float32)
        im = Image.fromarray(np.uint8(a*255)).resize((rw,rh), Image.Resampling.BICUBIC)
        noise.append(np.asarray(im, np.float32)/255.0-.5)
    # Background: subtle deep-space grain, not stars/galaxy icons.
    bg = np.zeros((rh,rw,3), np.float32)
    vignette = np.clip(1 - .30*(X*X+Y*Y), .35, 1)
    bg[:,:,0] = 1.0 + 1.5*vignette
    bg[:,:,1] = 1.5 + 2.1*vignette
    bg[:,:,2] = 5.0 + 6.0*vignette
    background = Image.fromarray(np.uint8(np.clip(bg,0,255)), 'RGB').convert('RGBA')
    total = int(round(fps*duration))
    font_title = load_font(max(13,rh//25), True)
    font_sub = load_font(max(7,rh//65), False)
    font_hud = load_font(max(8,rh//48), True)
    out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    prev = Path(preview) if preview else None
    if prev: prev.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), format='ffmpeg', mode='I', fps=fps,
        codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=2,
        ffmpeg_log_level='error')
    sample_indices = sorted(set([int(total*.08), int(total*.28), int(total*.52), int(total*.76), total-1]))
    contact = []
    try:
        for fi in range(total):
            u = fi/max(1,total-1)
            # A smooth, ever-expanding blast envelope: it does not collapse or shrink.
            # Radius controls the evolving coordinate field, not a scaled sphere sprite.
            a_rad = math.sqrt(max(u, 1e-4))  # radiation-era FLRW scale factor, normalized to a_end=1
            expansion = 0.025 + 1.52*a_rad
            phase = u*7.2
            # Coherent multiscale density texture, carried outward with the plasma.
            qx = X/(expansion+0.045); qy = Y/(expansion+0.045)
            nfield = (0.42*noise[0] + 0.29*noise[1] + 0.19*noise[2] + 0.10*noise[3])
            adv = (0.55*np.sin(4.6*qx + 2.8*qy - phase) +
                   0.38*np.sin(7.2*qy - 2.1*qx + phase*.77) +
                   0.22*np.cos(11.0*qx + 5.0*qy + phase*1.31))
            turb = np.tanh(1.25*(adv + 2.2*nfield))
            # Multi-mode corrugation makes the shock fronts violently irregular.
            corr = (1 + .105*np.sin(3*TH-phase*.9) + .075*np.sin(7*TH+phase*1.3)
                    + .045*np.cos(13*TH-phase*1.7) + .035*np.sin(19*TH+phase*2.1)
                    + .055*turb)
            # Slightly off-axis, drifting asymmetry avoids a perfect centered ball.
            cx = .035*np.sin(phase*.44); cy = .025*np.cos(phase*.61)
            dx, dy = X-cx, Y-cy
            rad = np.sqrt(dx*dx+dy*dy)
            local_theta = np.arctan2(dy,dx)
            corr2 = (1 + .12*np.sin(4*local_theta-phase) + .065*np.sin(9*local_theta+phase*1.4)
                     + .04*np.cos(15*local_theta-phase*1.7) + .045*turb)
            front_r = expansion*corr2
            # Broad outer shock plus two inner compression waves, each with its own width.
            w0 = .035 + .045*u
            outer = np.exp(-((rad-front_r)/(w0+1e-4))**2)
            inner1 = np.exp(-((rad-front_r*.78)/(.050+.025*u))**2)
            inner2 = np.exp(-((rad-front_r*.56)/(.065+.03*u))**2)
            precursor = np.exp(-((rad-front_r*1.075)/(.075+.025*u))**2)
            # Interior plasma is a turbulent volume, with voids and dense billows.
            inside = np.clip(1/(1+np.exp(np.clip((rad-front_r*1.08)/(.10+.04*u),-40,40))),0,1)
            clumps = np.clip(.62 + .52*turb + .30*np.sin(9*qx+5*qy+phase)*np.cos(6*qy-3*qx-phase),0,1.45)
            sheets = np.clip(.5 + .5*np.sin(17*qx + 10*np.sin(4*qy+phase) - phase*1.5),0,1)
            volume = inside*(.42 + .88*clumps + .32*sheets)
            # Curved turbulent filaments embedded in the volume rather than simple rings.
            filament_phase = (8.5*local_theta + 8.0*rad/(expansion+.02)
                              + 2.8*np.sin(5*local_theta+phase) + 2.0*turb + phase*1.5)
            filaments = np.exp(-(np.sin(filament_phase)/.115)**2) * inside * (.22+.55*clumps)
            # The first flash is a short-lived intensity peak, followed by a sustained blast.
            ignition = math.exp(-((u-.055)/.055)**2)
            shock_energy = (1.22*outer + .53*inner1 + .33*inner2 + .28*precursor)
            plasma_energy = 1.18*volume + .88*filaments + .38*shock_energy
            plasma_energy *= (0.92 + .22*np.sin(phase*1.8 + 2.7*turb))
            plasma_energy += 1.9*ignition*np.exp(-(rad/(.065+.12*u))**2)
            plasma_energy = np.clip(plasma_energy*1.85,0,2.5)
            # Hotter early; progressively cooler material as the expansion proceeds.
            # Display colour follows adiabatic T proportional to 1/a, logarithmically mapped.
            temp_base = np.clip(math.log(1.0/a_rad)/math.log(100.0), 0.0, 1.0)
            temp = np.clip(temp_base + .18*outer + .10*inner1 + .08*turb,0,1)
            rgb = color_grade(plasma_energy,temp)
            # Add dark density channels and very bright shock edges.
            rgb *= np.clip(.58 + .82*clumps + .28*sheets, .22, 1.45)[...,None]
            edge = np.clip(outer*1.45 + inner1*.35,0,1)
            rgb += edge[...,None]*np.array([.38,.48,.62],np.float32)
            # Dark attenuation behind dense knots gives depth and contrast.
            rgb *= (1-.18*np.clip(clumps-.8,0,.6))[...,None]
            rgb = np.clip(rgb,0,1)
            arr = np.uint8(rgb*255)
            frame = Image.fromarray(arr,'RGB').convert('RGBA')
            # Soft volumetric bloom on a separate layer, not a uniform circular halo.
            bloom = frame.filter(ImageFilter.GaussianBlur(max(3,rh/105)))
            # Keep bloom restrained so fine plasma structures survive.
            frame = Image.blend(frame,bloom,0.58)
            # Advected 3-D ejecta tracers: each tracer has its own speed and direction.
            travel = (u**.92)*expansion*(.78 + .30*speeds)
            xyz = launch + dirs*travel[:,None]
            # A mild evolving shear bends trajectories; not a rigid rotation.
            xyz[:,0] += .07*np.sin(xyz[:,1]*4.2+phase)*u
            xyz[:,2] += .05*np.sin(xyz[:,0]*3.8-phase*.7)*u
            persp = 1/(1-.12*xyz[:,2])
            px = (rw*.5 + xyz[:,0]*(rh*.49)*persp).astype(np.int32)
            py = (rh*.50 - xyz[:,1]*(rh*.49)*persp).astype(np.int32)
            good = (px>=1)&(px<rw-1)&(py>=1)&(py<rh-1)
            # Vectorized particle splatting: every tracer contributes to pixel density.
            visible = np.flatnonzero(good)
            if visible.size:
                # Bound draw load deterministically while retaining thousands of tracers.
                stride = max(1, int(math.ceil(visible.size / 6000)))
                visible = visible[::stride]
                flat_idx = py[visible].astype(np.int64) * rw + px[visible].astype(np.int64)
                pulse = (0.50 + 0.50*np.sin(visible.astype(np.float32)*0.37 + phase))
                pweight = (0.34 + 0.66*pulse).astype(np.float32)
                particle_rgb = np.zeros((rh*rw,3), dtype=np.float32)
                for channel in range(3):
                    particle_rgb[:,channel] = np.bincount(
                        flat_idx, weights=pcols[visible,channel]*pweight, minlength=rh*rw)
                pmax = max(1e-5, float(particle_rgb.max(initial=0.0)))
                particle_rgb = np.clip(particle_rgb.reshape(rh,rw,3)/pmax*0.78, 0, 1)
                particle_u8 = np.uint8(particle_rgb*255)
                particle_alpha = np.uint8(np.clip(particle_rgb.max(axis=2)*220.0, 0, 220))
                tracer_rgba = np.dstack((particle_u8, particle_alpha))
                tracer = Image.fromarray(tracer_rgba,'RGBA')
                tracer_glow = tracer.filter(ImageFilter.GaussianBlur(max(2,rh/155)))
                frame = Image.alpha_composite(frame,tracer_glow)
                frame = Image.alpha_composite(frame,tracer)
            # White-hot initial flash fills the screen briefly, then reveals the plasma.
            if u < .10:
                f=math.exp(-((u-.018)/.030)**2)*.42
                flash=Image.new('RGBA',(rw,rh),(235,245,255,int(255*f)))
                frame=Image.alpha_composite(frame,flash)
            # Minimal cinematic HUD; equations correspond to the radiation-era background model.
            overlay=Image.new('RGBA',(rw,rh),(0,0,0,0)); d=ImageDraw.Draw(overlay,'RGBA')
            pad=max(8,rw//70)
            d.rounded_rectangle((pad,pad,rw-pad,pad+int(rh*.135)),radius=9,
                fill=(3,7,17,178),outline=(115,174,255,105),width=1)
            d.text((pad+10,pad+5),'SM19  |  BIG BANG — HOT PLASMA EXPANSION',font=font_title,fill=(240,246,255,255))
            d.text((pad+11,pad+int(rh*.085)),'TURBULENT PLASMA  •  MULTIPLE SHOCK FRONTS  •  ADVECTED EJECTA',font=font_sub,fill=(155,198,255,255))
            # Bottom diagnostic bar with dimensionless model time and radiation-era scalings.
            bh=int(rh*.105); top=rh-bh-pad
            d.rounded_rectangle((pad,top,rw-pad,rh-pad),radius=8,fill=(3,7,17,190),outline=(100,150,220,85),width=1)
            # Radiation-era scale factor and adiabatic radiation cooling are the displayed relations.
            tdim=max(1e-4,u)
            a_rad=math.sqrt(tdim)
            temp_ratio=1/a_rad
            eq=f'a(t) / a_end = (t / t_end)^1/2     |     T(t) / T_end = 1 / a(t)     |     frame time = {u:0.3f}'
            d.text((pad+10,top+6),eq,font=font_hud,fill=(217,230,250,255))
            # Thin progress line; no fake time units.
            line_y=rh-pad-4
            d.rounded_rectangle((pad+8,line_y,rw-pad-8,line_y+2),radius=1,fill=(65,79,104,255))
            d.rounded_rectangle((pad+8,line_y,pad+8+int((rw-2*pad-16)*u),line_y+2),radius=1,fill=(74,190,255,255))
            frame=Image.alpha_composite(frame,overlay)
            rgb_final=frame.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
            writer.append_data(np.asarray(rgb_final,dtype=np.uint8))
            if fi in sample_indices:
                contact.append(rgb_final.copy())
            if prev and fi==sample_indices[len(sample_indices)//2]:
                rgb_final.save(prev)
            if fi==0 or (fi+1)%max(1,fps*2)==0 or fi==total-1:
                print(f'frame {fi+1}/{total} ({100*(fi+1)/total:.1f}%)')
    finally:
        writer.close()
    if not out.is_file() or out.stat().st_size < 100_000:
        raise RuntimeError('MP4 output missing or unexpectedly small.')
    # Contact sheet to inspect the evolution, using sampled rendered frames.
    sheet_w=640; tile_w=sheet_w//2; tile_h=int(tile_w*height/width)
    sheet=Image.new('RGB',(sheet_w,tile_h*math.ceil(len(contact)/2)),(3,5,12))
    for i,im in enumerate(contact):
        im.thumbnail((tile_w,tile_h),Image.Resampling.LANCZOS)
        sheet.paste(im,((i%2)*tile_w,(i//2)*tile_h))
    contact_path=out.with_name(out.stem+'_contact_sheet.png')
    sheet.save(contact_path)
    # Report values are explicitly dimensionless/schematic: no fabricated SI explosion time or radius.
    report_data={
      'status':'success','title':'SM19 Big Bang-style hot-plasma blast animation',
      'output_video':str(out.resolve()),'preview_image':str(prev.resolve()) if prev else None,
      'contact_sheet':str(contact_path.resolve()),'resolution_px':[width,height],
      'fps':fps,'frame_count':total,'duration_seconds':total/fps,
      'particle_tracers':particles,'seed':seed,
      'render_method':'Per-frame evolving turbulent density/temperature display fields, irregular shock fronts, advected 3-D tracer particles, bloom and H.264 encoding.',
      'equations_displayed':[
        'Radiation-era scale factor: a(t)/a_end = (t/t_end)^(1/2) (drives plotted expansion envelope)',
        'Adiabatic radiation cooling: T(t)/T_end = 1/a(t) (drives displayed colour-temperature index)'
      ],
      'scientific_scope':'Cinematic Big Bang-inspired hot-plasma expansion visualization. The large-scale plotted envelope uses the radiation-era FLRW relation a(t) proportional to t^(1/2), and the colour temperature index uses T proportional to 1/a. The standard Big Bang is not a point explosion into pre-existing empty space. Irregular shock-like brightness layers, turbulence, tracer paths and false-colour emission are visualization fields, not a solved relativistic plasma simulation.',
      'runtime_seconds':round(time.perf_counter()-started,2),
      'output_bytes':out.stat().st_size
    }
    Path(report).write_text(json.dumps(report_data,indent=2),encoding='utf-8')
    print('VIDEO',out.resolve())
    print('PREVIEW',prev.resolve() if prev else '')
    print('CONTACT',contact_path.resolve())
    print('REPORT',Path(report).resolve())
    print('SIZE_MB',round(out.stat().st_size/1024**2,2))
    print('RUNTIME_SECONDS',report_data['runtime_seconds'])
    return report_data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='/mnt/data/SM19_BigBang_Blast_Animation_1080p.mp4')
    p.add_argument('--preview',default='/mnt/data/SM19_BigBang_Blast_Preview.png')
    p.add_argument('--report',default='/mnt/data/SM19_BigBang_Blast_Report.json')
    p.add_argument('--width',type=int,default=1920); p.add_argument('--height',type=int,default=1080)
    p.add_argument('--fps',type=int,default=15); p.add_argument('--duration',type=float,default=6.0)
    p.add_argument('--particles',type=int,default=2500); p.add_argument('--seed',type=int,default=19019)
    a=p.parse_args()
    render(a.output,a.preview,a.report,a.width,a.height,a.fps,a.duration,a.particles,a.seed)
if __name__=='__main__': main()
