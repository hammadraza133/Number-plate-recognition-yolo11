<div align="center">

<img src="assets/banner.svg" alt="Number Plate Detection & Recognition" width="100%"/>

<a href="#-quick-start">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&duration=2600&pause=700&color=00E5FF&center=true&vCenter=true&width=760&lines=Detect+%E2%86%92+Track+%E2%86%92+Localise+%E2%86%92+Read+%E2%86%92+Vote;Classical+CV+vs+YOLO11%2C+measured+on+8%2C823+images;Live+dashboard+%C2%B7+privacy+mode+%C2%B7+unseen+Pakistani+traffic" alt="Typing SVG"/>
</a>

<br/>

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/YOLO11-Ultralytics-00E5FF?style=for-the-badge&logo=yolo&logoColor=black"/>
<img src="https://img.shields.io/badge/OpenCV-5.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<br/>
<img src="https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=black"/>
<img src="https://img.shields.io/badge/Gradio-live%20demo-FF7C00?style=for-the-badge&logo=gradio&logoColor=white"/>
<img src="https://img.shields.io/badge/Dataset-CC%20BY%204.0-34D399?style=for-the-badge"/>
<img src="https://img.shields.io/badge/API%20keys-none%20needed-7C5CFF?style=for-the-badge"/>

<br/><br/>

**[Overview](#-overview)** · **[Pipeline](#-pipeline)** · **[Approaches](#-two-approaches-compared)** · **[Datasets](#-datasets)** · **[Results](#-results)** · **[Quick start](#-quick-start)** · **[Ethics](#-ethics--privacy)** · **[Team](#-team)**

</div>

---

## ⚡ Overview

An end-to-end **Automatic Number Plate Recognition (ANPR)** system built for the **CSL-464 Computer Vision Lab** semester project (Complex Computing Activity) at **Bahria University Karachi**.

The system takes raw traffic video, **detects vehicles**, **tracks** each one, **localises** its plate, **reads** the characters, and **combines** dozens of noisy readings into one confident plate. It shows everything on a **live dashboard** beside the video.

<table>
<tr>
<td width="50%" valign="top">

### 🎯 What it does
- 🚘 Detects cars, motorbikes, buses and trucks (**YOLO11n**)
- 🛰️ Gives each vehicle a stable ID (**ByteTrack**)
- 🔲 Finds plates two ways: **classical CV** and **YOLO11**
- 🔤 Reads plates with **fast-plate-ocr** or **EasyOCR**
- 🗳️ Fuses reads with **character-level voting**
- 📊 Shows a live dashboard, logs every read, times every stage

</td>
<td width="50%" valign="top">

### 🧪 What it proves
- 📐 Classical vs deep learning on **882 labelled test images**
- 📈 Precision, recall, F1, IoU, **AP50**, FPS
- 🧩 Two OCR engines × two voting methods
- 🔍 Failure-case galleries for every method
- 🌏 Tested on **unseen Pakistani traffic**
- 🔒 **Privacy mode**: blurred plates and hashed logs

</td>
</tr>
</table>

> [!TIP]
> **Demo GIF:** after a run, make one from the output video and save it as `assets/demo.gif`:
> ```bash
> ffmpeg -ss 5 -t 6 -i outputs/video/anpr_dashboard.mp4 -vf "fps=12,scale=900:-1:flags=lanczos" -loop 0 assets/demo.gif
> ```
> Then uncomment the line below.

<!-- <div align="center"><img src="assets/demo.gif" width="90%" alt="Live dashboard demo"/></div> -->

---

## 🧬 Pipeline

<div align="center">
<img src="assets/pipeline.svg" alt="Animated pipeline" width="100%"/>
</div>

```mermaid
flowchart LR
    A[🎞️ Frame<br/>decode + resize] --> B[🚘 Vehicle detection<br/>YOLO11n · FP16]
    B --> C[🛰️ Tracking<br/>ByteTrack IDs]
    C -->|every 2nd frame<br/>car ≥ 90 px, not locked| D{🔲 Plate localisation}
    D -->|A| D1[Classical<br/>bilateral · black-hat · Sobel<br/>Otsu · morphology · contours]
    D -->|B| D2[YOLO11s<br/>batched · FP16]
    D1 --> E[🔤 OCR<br/>fast-plate-ocr · EasyOCR]
    D2 --> E
    E --> F[🗳️ Post-processing<br/>format fix · char-level voting · lock]
    F --> G[📊 Dashboard video<br/>CSV logs · privacy mode]

    classDef core fill:#0b1424,stroke:#00e5ff,color:#e8eef7;
    classDef out fill:#00e5ff22,stroke:#00e5ff,color:#e8eef7;
    class A,B,C,D,D1,D2,E,F core;
    class G out;
```

<details>
<summary><b>🔬 Character-level voting: the post-processing step</b></summary>

<br/>

Each frame's OCR read has its errors in different places. Instead of voting on whole strings, every **character position** is voted on, with each vote weighted by OCR confidence:

$$\hat{c}_i = \arg\max_{c} \sum_{r:\ r_i = c} \text{conf}(r)$$

A country pattern (UK `LLDDLLL`) first corrects letter/digit confusions by position (`0↔O`, `1↔I`, `5↔S`, `8↔B`). A vehicle is **locked** after 5 valid reads with at least 85% agreement.

```
reads   GXI50GJ   GX150GJ   GXIS0GJ   GX15OGJ
format  GX15OGJ   GX15OGJ   GX15OGJ   GX15OGJ   →   GX15OGJ ✓
```

</details>

---

## ⚔️ Two approaches compared

<table>
<tr>
<th width="50%">🅰️ Classical computer vision</th>
<th width="50%">🅱️ Deep learning</th>
</tr>
<tr>
<td valign="top">

No training, CPU only, every step explainable:

1. **Bilateral filter**: removes noise, keeps edges
2. **Black-hat** (17×5): picks out dark characters
3. **Sobel x** + **closing**: merges character strokes
4. **Otsu** + opening/closing: segmentation
5. **Contours**: aspect ratio 1.8–7
6. **Canny density** + **connected-component character count** + brightness: score
7. **NMS**

</td>
<td valign="top">

**YOLO11s** fine-tuned on licence plates:

- One-stage CNN detector
- Learns plate appearance from data
- Runs batched on all vehicle crops in a frame
- FP16 (`quantize=16`) on a T4 GPU
- Optional: **train our own YOLO11n** on Dataset A's train split for a comparison with no train/test overlap

</td>
</tr>
</table>

---

## 🗂️ Datasets

| | Dataset | Source | Size | Conditions | Role |
|:-:|---|---|---|---|---|
| **A** | License Plate Object Detection (COCO) | [🤗 keremberke/license-plate-object-detection](https://huggingface.co/datasets/keremberke/license-plate-object-detection) · CC BY 4.0 | **8,823** images (6,176 / 1,765 / **882** test) | Many countries, distances, angles, day and night | Detector benchmark |
| **B** | *Traffic Flow In The Highway*, Mike Bird | [Pexels 2103099](https://www.pexels.com/video/traffic-flow-in-the-highway-2103099/) | 30 s · 900 frames · 1080p | UK motorway at dusk, rear view | Development + 11 ground-truth plates |
| **C** | *Driving along a Busy Highway in Lahore* | [Pexels 16385744](https://www.pexels.com/video/driving-along-a-busy-highway-in-lahore-pakistan-16385744/) | 30 s · 1080p | 🇵🇰 Pakistani plates, daytime | **Unseen** demo only |

> [!NOTE]
> Everything downloads automatically from Hugging Face, Ultralytics and Pexels. **No Roboflow or other API key is needed.**

---

## 📈 Results

<sub>Measured on Google Colab · NVIDIA T4. Rows marked <code>fill</code> come from <code>outputs/report_tables.md</code> after a full run.</sub>

**🗳️ Voting method: same OCR reads, Dataset B** (measured)

| Post-processing | Exact plates | Character accuracy |
|---|:-:|:-:|
| Whole-string voting (baseline) | 3 / 10 | 72.9% |
| **Character-level voting + format (ours)** | **7 / 10** | **95.7%** |

**🔲 Plate localisation: Dataset A test, IoU ≥ 0.5**

| Method | Precision | Recall | F1 | Mean IoU | AP50 | FPS |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| 🅰️ Classical | `fill` | `fill` | `fill` | `fill` | `fill` | `fill` (CPU) |
| 🅱️ YOLO11s | `fill` | `fill` | `fill` | `fill` | `fill` | `fill` (T4) |

**🚀 Speed: Dataset B, whole system**

| Version | Plate det. | OCR | Draw + write | Throughput |
|---|:-:|:-:|:-:|:-:|
| v1 prototype | 77.0 ms | 47.7 ms | 50.0 ms | **4.9 FPS** |
| Final (batched · FP16 · gates · cached panel · FFmpeg pipe) | `fill` | `fill` | `fill` | `fill` |

<details>
<summary><b>🔍 Known failure cases</b></summary>

<br/>

| Failure | Example | Cause |
|---|---|---|
| Text-like false positive (classical) | "POLICE" lettering picked over the plate | Rule-based scoring can't tell text apart from plates |
| Empty reads | 760 of 1,854 v1 reads | Plates under 40 px, motion blur at dusk |
| Persistent one-character error | `OU62HYJ` → `OU82HYJ` | 6 and 8 look alike at low resolution |
| Duplicate vehicle | Same plate under two IDs | Tracker ID switch during occlusion |

</details>

---

## 🚀 Quick start

```text
1. Open Google Colab → File → Upload notebook → ANPR_CV_Project.ipynb
2. Runtime → Change runtime type → T4 GPU
3. Runtime → Run all            (≈ 25–35 min, downloads ANPR_outputs_v3.zip at the end)
```

<details>
<summary><b>⚙️ Key settings (<code>CFG</code> class)</b></summary>

<br/>

| Setting | Default | Meaning |
|---|---|---|
| `DETECTOR` | `"yolo"` | `"yolo"` or `"classical"` |
| `OCR_ENGINE` | `"fast_plate_ocr"` | `"fast_plate_ocr"` or `"easyocr"` |
| `DEV_VIDEO` / `UNSEEN_VIDEO` | `uk_highway` / `lahore_highway` | Also: `lahore_roads`, `traffic_jam` |
| `EVAL_MAX_IMAGES` | `None` | e.g. `300` for a quicker benchmark |
| `RUN_COMPARISONS` | `True` | End-to-end runs with EasyOCR and the classical detector |
| `MIN_PLATE_WIDTH` | `40` | Skip plates too small to read |
| `LOCK_VOTES` / `LOCK_AGREE` | `5` / `0.85` | When a plate is considered final |

</details>

<details>
<summary><b>🎛️ Live demo for the viva</b></summary>

<br/>

Set `RUN_GRADIO = True` in **§9.1** and run the cell. You get a public link with three inputs: **video upload**, **image upload** and **webcam snapshot**. There is also a **privacy-mode** switch.

</details>

### 📁 Structure

```
📦 ANPR-CV-Project
 ┣ 📓 ANPR_CV_Project.ipynb      ← complete source (13 sections)
 ┣ 📄 README.md
 ┣ 🖼️ assets/                    ← banner.svg · pipeline.svg · team.svg · demo.gif
 ┗ 📂 outputs/  (generated)
    ┣ 🎞️ video/     anpr_dashboard.mp4 · privacy_mode_demo.mp4 · compare_*.mp4
    ┣ 🌏 unseen/    unseen_lahore_highway.mp4 · results_unseen.csv
    ┣ 📊 logs/      comparison_*.csv · results.csv · ocr_log.csv · timing.csv
    ┣ 🖼️ figures/   PR curves · classical steps · gallery · performance
    ┣ ❌ failures/  FN / FP galleries
    ┗ 📝 report_tables.md
```

---

## 🔒 Ethics & privacy

> [!IMPORTANT]
> A number plate identifies a vehicle's owner, so plate numbers are **personal data**.

| | Safeguard |
|:-:|---|
| 🫥 | **Privacy mode**: plates blurred in the video, dashboard text masked (`EY*****`), logs store only salted SHA-256 hashes |
| 📜 | Only openly licensed public data. No plate is ever linked to an owner (PECA 2016 / GDPR) |
| 🗑️ | Logs stay in a temporary Colab session. Delete them after evaluation, and never commit real plate data |
| ⚖️ | Accuracy on unseen Pakistani plates is reported honestly, and the gap from mostly foreign training data is acknowledged |
| 👁️ | A human must review results before any enforcement action |

---

## 👥 Team

<div align="center">
<img src="assets/team.svg" alt="Team" width="100%"/>
</div>

<div align="center">

| Collaborator | Role |
|---|---|
| **Muhammad Hammad Raza** | _add role_ |
| **Abdul Rafay** | _add role_ |
| **Muhammad Umer** | _add role_ |

**Course:** CSL-464 Computer Vision Lab · BS (RIS) 7 · **Instructor:** Amna Iftikhar

</div>

---

<details>
<summary><b>📚 Credits & licences</b></summary>

<br/>

- **Dataset A:** Roboflow Universe *License Plate Recognition*, CC BY 4.0, via [keremberke on Hugging Face](https://huggingface.co/datasets/keremberke/license-plate-object-detection)
- **Plate detector weights:** [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection), AGPL-3.0
- **Ultralytics YOLO11:** AGPL-3.0 · **EasyOCR:** Apache-2.0 · **fast-plate-ocr:** MIT
- **Videos:** Pexels, by Mike Bird and Wallpapers Hub
- **References:** ByteTrack (Zhang et al., ECCV 2022) · CRAFT (Baek et al., CVPR 2019) · CRNN (Shi et al., TPAMI 2017) · Otsu (1979) · Canny (1986)

For educational use only.

</details>

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:00E5FF,100:7C5CFF&height=110&section=footer&text=detect%20·%20track%20·%20read&fontSize=20&fontColor=05070d&animation=twinkling" width="100%"/>

</div>
