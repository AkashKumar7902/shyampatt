# Whose material this is

The code in this repository is under the MIT licence (`LICENSE`). The material below belongs to others.

| What | Where it is here | Terms |
|---|---|---|
| Frames, captions and slide PDFs of 12 NPTEL lectures | `data/lectures/`, `web/frames`, `web/strips`, `kaggle/example_pages/` | The footer of nptel.ac.in states Creative Commons Attribution-NonCommercial-ShareAlike. YouTube's own licence field says Creative Commons Attribution for 4 of the 12 and nothing (its standard licence) for the other 8. `data/lectures/catalog.json` records both for each lecture, with the lecturer, institute and link. |
| Frames of NPTEL's GATE solution videos | small copies in `web/gate/`; the full frames are not here, `scripts/gate.py` fetches them again | The same NPTEL footer. Some frames show the printed exam question. |
| GATE question papers and official answer keys | the official answers as numbers in `data/gate/questions.json`; no question text and no paper | All rights reserved by the organising institutes. |
| LectureVideoDB (Dutta, Mathew, Krishnan, Jawahar, ICFHR 2018) | ids, word counts, search words, and the models' readings; no frame | No licence is stated. |
| ViDoRe v3, pharmaceuticals | question ids and queries | Annotations CC BY 4.0. |
| Patram 1.5 7B (BharatGen), Qwen2.5-VL-7B-Instruct, multilingual-e5-small | not included; their answers and vectors are in `cache/` | See each model's page on Hugging Face. |
| STIX Two Text, Tiro Devanagari Hindi, IBM Plex Mono; KaTeX | `web/fonts/`, `web/vendor/katex/` | SIL Open Font Licence; MIT. The licence files are beside them. |
| YuNet face detector (OpenCV zoo) | `shyampatt/models/` | MIT, as stated in the OpenCV zoo. |

Lecturers: M.B. Patil, Bhaskar Roy, A M Pradeep, T.I. Eldho, A.W. Date, Urjit A. Yajnik, Dwaipayan Mukherjee (IIT Bombay); Rajib Mall (IIT Kharagpur); Dilip P. Patil, C. Pandu Rangan (IISc Bangalore); Raghunath Tewari, Priyanka Ghosh (IIT Kanpur); V. Balakrishnan (IIT Madras).

If something of yours is here and should not be, open an issue and it will be taken out.

Also in this repository:

- `shyampatt/models/face_detection_yunet_2023mar.onnx`: the YuNet face detector from the OpenCV model zoo (MIT).
- `data/lectures/*/slides.pdf` and `transcript.pdf`: NPTEL course material, under the same terms as the lectures (CC BY-NC-SA).
- `cache/tesseract/gate.json`: for the GATE frames, only the one number the baseline reads, not the questions.
