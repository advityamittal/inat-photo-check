# inatcheck

Helps iNaturalist curators find photos that were probably copied from someone else or AI-generated, so they can check those first instead of going through photos one by one.

It only reads. It never flags, comments or changes anything on iNaturalist; a curator looks at the reasons and decides.

Early days: right now it finds near-duplicate photos in a folder (the same picture re-uploaded under different accounts, re-saved, resized or lightly cropped). Fetching from iNaturalist, metadata checks and an AI-image score come next.

## Try it

    pip install -r requirements.txt
    python -m inatcheck dups PHOTO_DIR

`PHOTO_DIR` has one folder per account with that account's photos in it (`PHOTO_DIR/<account>/<photo>.jpg`). Groups that span more than one account are marked `ACROSS ACCOUNTS`. Add `--json` for machine-readable output.

## How it works

Each photo gets two 64-bit perceptual hashes (a DCT hash and a difference hash). Two photos count as the same picture when both hashes are close (Hamming distance at most 10 and 12 by default; both are options). Re-encoding, resizing, brightness and grayscale barely move the hashes; small crops move them more, and large crops or mirrored copies aren't found by hashes at all.

## Tests

    pip install -r requirements-dev.txt
    python -m pytest -q

The tests use synthetic images generated from a seed, not real photos.

## Licence

MIT
