import os, shutil, subprocess, tempfile
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from starlette.background import BackgroundTask
from openai import OpenAI

app = FastAPI(title="KINO TRANSLATE AI")
MAX_BYTES = 250 * 1024 * 1024
ALLOWED = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a"}
PAGE = """<!doctype html><html lang="uz"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KINO TRANSLATE AI</title><style>*{box-sizing:border-box}body{margin:0;background:#0b1020;color:#f4f6ff;font:16px Arial;min-height:100vh;display:grid;place-items:center;padding:22px}main{width:min(680px,100%);background:#151d33;border:1px solid #293653;border-radius:22px;padding:28px}h1{font-size:clamp(28px,6vw,42px)}p{color:#b8c3dc;line-height:1.6}input{width:100%;padding:15px;border:1px dashed #63749b;border-radius:12px;background:#0d1528;color:white;margin:18px 0}button{width:100%;padding:15px;border:0;border-radius:12px;background:#477bff;color:white;font-weight:bold;font-size:16px}.note{font-size:13px;color:#9aa8c4}.status{margin-top:18px;color:#b9d1ff}</style></head><body><main><p>AI VIDEO DUBBING</p><h1>KINO TRANSLATE AI</h1><p>Videodagi nutqni aniqlash, o‘zbekchaga tarjima qilish va sun’iy ovoz bilan MP4 tayyorlash.</p><form id="form"><input id="file" type="file" accept="video/*,audio/*" required><button id="btn">O‘zbekchaga tarjima qilish</button></form><div class="status" id="status"></div><p class="note">MVP: bitta standart sun’iy ovoz. YouTube havolasidan import va aktyorlarni alohida dublyaj qilish hali yo‘q. Faqat foydalanish huquqingiz bor videolarni yuklang.</p></main><script>const form=document.getElementById('form'),btn=document.getElementById('btn'),status=document.getElementById('status');form.addEventListener('submit',async e=>{e.preventDefault();const f=document.getElementById('file').files[0];if(!f)return;btn.disabled=true;status.textContent='Fayl qayta ishlanmoqda...';try{const d=new FormData();d.append('file',f);const r=await fetch('/api/dub',{method:'POST',body:d});if(!r.ok){const j=await r.json().catch(()=>({detail:'Server xatosi'}));throw new Error(j.detail||'Xatolik')}const blob=await r.blob(),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='kino-uzbek-dub.mp4';a.click();URL.revokeObjectURL(url);status.textContent='Tayyor! MP4 yuklab olindi.'}catch(err){status.textContent='Xatolik: '+err.message}finally{btn.disabled=false}});</script></body></html>"""

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or "FFmpeg xatosi")[-1800:])

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE

@app.get("/health")
def health():
    return {"status": "ok", "service": "KINO TRANSLATE AI"}

@app.post("/api/dub")
async def dub(file: UploadFile = File(...)):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(503, "Serverda OPENAI_API_KEY sozlanmagan.")
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, "MP4, MOV, MKV, WEBM yoki audio fayl yuklang.")
    work = Path(tempfile.mkdtemp(prefix="kino_translate_"))
    try:
        source = work / ("source" + suffix)
        size = 0
        with source.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Fayl hajmi 250 MB dan oshmasin.")
                out.write(chunk)
        audio = work / "source.mp3"
        run(["ffmpeg", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(audio)])
        client = OpenAI()
        with audio.open("rb") as af:
            transcript = client.audio.transcriptions.create(model="whisper-1", file=af)
        original = transcript.text.strip()
        if not original:
            raise HTTPException(422, "Videoda aniqlanadigan nutq topilmadi.")
        translated = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Translate spoken dialogue into natural Uzbek in Latin script. Preserve meaning and names. Return only the translation."},
                {"role": "user", "content": original}
            ],
            temperature=0.2
        ).choices[0].message.content.strip()
        speech = work / "uzbek.mp3"
        with client.audio.speech.with_streaming_response.create(
            model="gpt-4o-mini-tts", voice="alloy", input=translated
        ) as response:
            response.stream_to_file(speech)
        output = work / "kino-uzbek-dub.mp4"
        run(["ffmpeg", "-y", "-i", str(source), "-i", str(speech),
             "-map", "0:v:0?", "-map", "1:a:0", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "25", "-c:a", "aac",
             "-shortest", "-movflags", "+faststart", str(output)])
        return FileResponse(str(output), media_type="video/mp4",
                            filename="kino-uzbek-dub.mp4",
                            background=BackgroundTask(shutil.rmtree, work, ignore_errors=True))
    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(500, "Qayta ishlashda xatolik: " + str(exc)[:900])
    finally:
        await file.close()
