# inat-photo-check

Finds iNaturalist photos that look copied from someone else, so curators know where to look first.

Read-only: it never flags, comments or changes anything. A curator decides.

## Results

Measured on real iNaturalist photos, December 2026.

**Finding copies.** 500 photos, each edited the way people edit copies, mixed in with 1,579 photos of the same species or group by other people:

| edit | found |
|---|---|
| heavy JPEG, shrunk to 240 px, greyscale, 2% crop | 99.8–100% |
| 5% crop | 98% |
| 10% crop | 50% |
| 20% crop, white border | 1–4% |
| mirrored | 0% |

False matches: 0 in 2.16 million photo pairs, 0 in the 4,277 same-species pairs.

**AI detectors.** Two open detectors on 520 photos uploaded in 2019–2021, before AI image generators were common, so presumed real:

| detector | real photos called AI |
|---|---|
| [Organika/sdxl-detector](https://huggingface.co/Organika/sdxl-detector) | 14.0% |
| [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector) | 10.0% |

Many of those scored 1.00. Don't flag anyone's photo on a detector score alone.

## Use it

```bash
pip install -r requirements.txt
python -m inatcheck photos ./photos --d1 2026-12-01 --max-photos 200   # openly licensed photos only
python -m inatcheck dups ./photos                                      # near-duplicates, across accounts
```

AI score (optional): `pip install -r requirements-ai.txt`, then `python -m inatcheck aiscore ./photos`.

The rest of the code (downloading photos, the AI score, the measurements above) is landing here PR by PR. What's in so far: [docs/usage.md](docs/usage.md).

## How it works

Two perceptual hashes per photo. Two photos match when both hashes are close. It asks the public API for at most one request a second, caches every answer, and never fetches photos iNaturalist has hidden.

## Limits

- Misses mirrored, bordered and heavily cropped copies.
- The copies in the test are simulated edits, not real thefts.
- How well the detectors catch real AI images isn't measured yet.

## Licence

MIT for the code. Downloaded photos keep their own Creative Commons licences.
