"""Write the Discussion and Conclusion into the IEEE paper, in place of their notes.

    python merge_discussion_into_paper.py paper_in.docx paper_out.docx

Strict OOXML, edited as XML. Only the BodyText paragraphs under the
Discussion and Conclusion headings change; extra notes there are removed.
"""
import copy
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

DISCUSSION = [
    "The model's pooled F1 of 0.86 lies within the range of agreement between two independent "
    "annotators (0.81 to 0.93), so its remaining window-level errors are of the same order as the "
    "disagreement between trained people labeling the same video. The annotators' disagreements "
    "were concentrated within a second of chewing-bout boundaries, and the model's errors were "
    "likewise concentrated at bout edges (Section III-D). At these boundaries the label itself is "
    "uncertain, which limits how far window-level F1 can rise without more consistent annotation.",

    "The original AIM-2 detector reported a per-participant F1 of 81.8% ± 10.1% using hand-crafted "
    "features and a support vector machine [3], against a mean of 84.4% ± 10.1% here. The "
    "comparison is indicative rather than direct, because the two studies used different "
    "participants, recording conditions, annotations and windows. Ghosh and Sazonov found that a "
    "residual network performed best among five deep architectures on free-living AIM-2 data [4]. "
    "In the present study, architectural additions such as channel attention, attention pooling, a "
    "transformer layer and the auxiliary chew output changed F1 by less than the seed-to-seed "
    "variation, whereas the choice between time-domain and frequency-domain input changed it by "
    "0.063 and halved the false alarms. With about 24 h of annotated recording, how the signal was "
    "presented to the network mattered more than the architecture built on it, and a compact "
    "network of 47,282 parameters was sufficient.",

    "The auxiliary chew output did not carry useful chewing-rate information, whereas counting "
    "peaks in the band-passed optical signal did, with no training. The two rate definitions "
    "behaved differently. Rates while chewing varied little between meals (61 to 112 chews per "
    "minute), so small counting errors obscured the differences and the estimates were compressed "
    "toward the mean. Rates over the whole meal varied far more (18 to 104 chews per minute), "
    "mainly with the time spent pausing, and the estimate tracked them closely. The remaining "
    "compression and the 13% median error are likely due to effects not separated here: small "
    "fluctuations during pauses inside eating windows counted as peaks, closely spaced chews "
    "missed by the minimum peak spacing, and annotated chews outside the eating windows, where no "
    "peaks are counted.",

    "Several limitations apply. All meals were eaten in a supervised laboratory, so performance in "
    "free-living conditions, with walking, conversation and snacking, remains untested. Most "
    "sessions were labeled by a single annotator, and agreement was measured on four sessions. The "
    "8 s window cannot resolve chewing interrupted every few seconds, which accounted for one of the "
    "lowest-scoring participants. Each participant contributed one or two sessions, so "
    "per-participant scores are sensitive to a single unusual meal. Some settings, including the "
    "learning rate, the number of validation participants and the window length, were chosen by "
    "comparing leave-one-subject-out results, which may make the reported score slightly "
    "optimistic, although the differences between settings were small. Finally, chewing rate was "
    "evaluated on annotated rather than detected eating windows, so it measures the rate method in "
    "isolation.",
]
CONCLUSION = [
    "A compact convolutional neural network detected eating from raw AIM-2 signals in participants "
    "it had never seen, with a pooled F1 of 0.86, within the range of agreement between two human "
    "annotators. It found 91.9% of eating episodes and every session that contained eating. The "
    "input representation, rather than the architectural components, determined performance, and "
    "chewing rate over a meal was estimated from the optical signal without training (r = 0.97). "
    "Future work will extend double annotation, test shorter windows for brief chewing, calibrate "
    "the chewing-rate estimate, and evaluate the model in free-living conditions.",
]


def main(src, dst):
    work = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        z.extractall(work)
    doc = work / "word" / "document.xml"
    tree = etree.parse(str(doc))
    root = tree.getroot()
    W = root.nsmap["w"]
    q = lambda n: f"{{{W}}}{n}"                                              # noqa: E731
    body = root.find(q("body"))

    def style(p):
        s = p.find(f"{q('pPr')}/{q('pStyle')}")
        return s.get(q("val")) if s is not None else ""

    def fill(p, text):
        for r in p.findall(q("r")):
            p.remove(r)
        r = etree.SubElement(p, q("r"))
        t = etree.SubElement(r, q("t"))
        t.text = text
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")

    def replace(heading, paragraphs):
        kids = list(body)
        start = next(i for i, p in enumerate(kids)
                     if style(p) == "Heading1" and "".join(p.itertext()).strip() == heading)
        notes = []
        for p in kids[start + 1:]:
            if style(p).startswith("Heading"):
                break
            if style(p) == "BodyText":
                notes.append(p)
        fill(notes[0], paragraphs[0])
        after = notes[0]
        for text in paragraphs[1:]:
            new = copy.deepcopy(notes[0])
            fill(new, text)
            after.addnext(new)
            after = new
        for extra in notes[1:]:
            body.remove(extra)

    replace("Discussion", DISCUSSION)
    replace("Conclusion", CONCLUSION)
    tree.write(str(doc), xml_declaration=True, encoding="UTF-8", standalone=True)
    tmp = Path(dst).with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(work / n, n)
    shutil.move(tmp, dst)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
