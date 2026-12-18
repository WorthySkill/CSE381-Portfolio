"""Usage:
  python main.py template                       write answer_sheet.pdf to print
  python main.py grade photos/ --key key.txt    grade a folder; writes scores.csv and items.csv
  python main.py eval                           30 simulated sheets with known answers
  python main.py demo

key.txt is one line of letters, for example ABCDABCD... (40 letters).
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import grader
import sheet
import simulate
from utils import caption, fit, read, row, save_gif, save_results


def write_reports(names, reads, key):
    with open("scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "student_id", "score", "out_of", "needs_review", "blank"])
        for n, r in zip(names, reads):
            g = grader.grade(r, key)
            w.writerow([n, g["id"] + ("" if r["id_ok"] else " (check)"), g["score"], len(key), " ".join(map(str, g["review"])), " ".join(map(str, g["blank"]))])
    fac, dis = grader.item_analysis(reads, key)
    with open("items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "key", "facility", "discrimination"])
        w.writerows([q + 1, sheet.OPTIONS[k], f"{a:.2f}", f"{b:.2f}"] for q, (k, a, b) in enumerate(zip(key, fac, dis)))
    return fac


def make(n, seed=0):
    rng = np.random.default_rng(seed)
    key = [int(k) for k in rng.integers(0, 4, sheet.QUESTIONS)]
    for _ in range(n):
        img, t = simulate.filled(rng, key, rng.uniform(0.55, 1.1))
        yield key, simulate.photograph(img, rng), t


def evaluate(n=30):
    right = total = odd_found = odd_all = false_flag = ids = silent = 0
    reads = []
    for key, photo, t in make(n):
        r = grader.read_sheet(photo)
        reads.append(r)
        ids += r["id"] == t["id"]
        for q, (a, s, want) in enumerate(zip(r["answers"], r["status"], t["answers"])):
            if q + 1 in t["odd"]:
                odd_all += 1
                odd_found += s in ("multiple", "ambiguous")
            else:
                total += 1
                right += a == want and s in ("ok", "blank")
                silent += a != want and s in ("ok", "blank")
                false_flag += s in ("multiple", "ambiguous")
    write_reports([f"sim{i + 1:02d}" for i in range(n)], reads, key)
    save_results({"sheets": n, "answers_read": total, "answers_read_right_pct": round(100 * right / total, 2), "student_ids_right": f"{ids}/{n}",
                  "double_marks_flagged": f"{odd_found}/{odd_all}", "wrong_without_a_flag": silent, "clean_answers_flagged": false_flag})


def demo():
    fr = []
    data = list(make(12, 3))
    reads = [grader.read_sheet(p) for _, p, _ in data]
    key = data[0][0]
    for (_, photo, _), r in list(zip(data, reads))[:4]:
        g = grader.grade(r, key)
        v = grader.draw(r, key)[640:1660, 130:1110]
        fr.append(row([caption(cv2.resize(photo, (450, 600)), "Phone photo"), caption(cv2.resize(v, (620, 600), interpolation=cv2.INTER_AREA), f"ID {g['id']}   {g['score']}/{len(key)}   review: {g['review'] or 'none'}")], 600))
    fac, _ = grader.item_analysis(reads, key)
    ch = np.full((600, 1070, 3), 255, np.uint8)
    for q, f in enumerate(fac):
        x = 40 + q * 25
        cv2.rectangle(ch, (x, 540 - int(440 * f)), (x + 17, 540), (170, 120, 50) if f >= 0.4 else (60, 80, 220), -1)
        if q % 5 == 4 or q == 0:
            cv2.putText(ch, str(q + 1), (x, 570), 0, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(ch, "Share of students answering right, by question (red: under 40%)", (40, 50), 0, 0.7, (40, 40, 40), 1, cv2.LINE_AA)
    fr.append(row([caption(ch, "Item analysis, 12 sheets")], 600))
    save_gif(fr, ms=1800, width=960)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["template", "grade", "eval", "demo"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--key")
    a = ap.parse_args()
    if a.cmd == "template":
        Image.fromarray(sheet.template()).save("answer_sheet.pdf", resolution=150)
        print("wrote answer_sheet.pdf: print at 100 % on A4")
    elif a.cmd == "grade":
        if not (a.folder and a.key):
            ap.error("grade needs a folder and --key")
        letters = [c for c in Path(a.key).read_text().upper() if c.isalpha()]
        if len(letters) != sheet.QUESTIONS or set(letters) - set(sheet.OPTIONS):
            ap.error(f"the key must hold {sheet.QUESTIONS} letters from {sheet.OPTIONS}")
        key = [sheet.OPTIONS.index(c) for c in letters]
        names, reads = [], []
        Path("output").mkdir(exist_ok=True)
        for p in sorted(Path(a.folder).iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                r = grader.read_sheet(read(p))
            except grader.SheetError as e:
                print(f"{p.name}: NOT GRADED, {e}")
                continue
            names.append(p.name); reads.append(r)
            cv2.imwrite(f"output/{p.stem}.jpg", grader.draw(r, key))
            print(p.name, grader.grade(r, key))
        if reads:
            write_reports(names, reads, key)
            print("wrote scores.csv and items.csv")
    else:
        evaluate() if a.cmd == "eval" else demo()
