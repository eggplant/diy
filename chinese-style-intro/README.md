# Introducing Claude Fable 5.2 · 中国风 发布短片

A 34-second, 1920×1080 launch-style film in the "Introducing …" manner (calm pacing, kinetic type, one idea per shot), redone in Chinese ink-wash (水墨) style. Everything is generated in code. There is no stock footage.

| 时间 | 镜头 |
|---|---|
| 0–5s | 一滴墨落下晕开 · "一滴墨 化万象" |
| 4–11s | 水墨山水层层浮现，红日、飞鸟、孤舟 · 竖排 "一笔一画 皆是思量" + 印章 |
| 10–16s | 三句动态字幕 + 朱砂笔触：思，更深一层 / 笔，更见匠心 / 言，更近人心 |
| 16–22s | 三幅卷轴展开：构（编程）· 文（写作）· 思（推理） |
| 22–34s | 梅枝、金线边框、圆相（ensō）中写 "寓"，"寓言" 印章落下 → **Introducing Claude Fable 5.2** |

## 文件
- `claude-fable-5.2-guofeng.mp4`: the finished video (H.264 + AAC)
- `index.html`: the animation. Open it in a browser to preview it (Space plays/pauses; drag the slider to scrub).
- `audio.py`: synthesizes the soundtrack (guzheng-like plucks in a pentatonic scale, a drone, seal knocks, a gong)
- `render.cjs`: renders the video frame by frame and muxes the audio
- `fonts/`: Ma Shan Zheng (calligraphy), Noto Serif SC and Cormorant Garamond, all under the OFL license. They are **subset to the characters used here**, so if you change the text you must swap in the full fonts.

## 重新渲染
```bash
python3 audio.py soundtrack.wav
node render.cjs claude-fable-5.2-guofeng.mp4 30   # needs Playwright + Chromium + ffmpeg
```
