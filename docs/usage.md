# inatcheck

Helps iNaturalist curators find photos that were probably copied from someone else or AI-generated, so they can check those first instead of going through photos one by one.

It only reads. It never flags, comments or changes anything on iNaturalist; a curator looks at the reasons and decides.

Early days: right now it finds near-duplicate photos in a folder (the same picture re-uploaded under different accounts, re-saved, resized or lightly cropped), and it can count the photo flags the public API shows for a search, along with how often a few simple checks fire on flagged and unflagged photos. It can also run an open AI-image detector on a folder of photos, and download the openly licensed photos of a search to run both on. A ranked report comes next.

## Try it

    pip install -r requirements.txt
    python -m inatcheck dups PHOTO_DIR

`PHOTO_DIR` has one folder per account with that account's photos in it (`PHOTO_DIR/<account>/<photo>.jpg`). Groups that span more than one account are marked `ACROSS ACCOUNTS`. Add `--json` for machine-readable output.

## Count flags in a search

    python -m inatcheck census --d1 2026-11-01 --pages 10

Reads observations with photos from the public API (newest first, 200 per page) and prints how many photos carry copyright, AI-generated, spam or other flags, resolved or not, and how many are hidden behind iNaturalist's placeholder image. It also runs a few checks that need no pixels on every photo and shows how often each one fires among photos with an open AI flag, an open copyright flag, resolved flags, and no flag:

- `ai_size`: the photo is exactly a standard AI-generator output size (1024x1024, 1792x1024, the SDXL sizes ...)
- `small_photo`: the long side is under 800 px, as with many pictures saved from websites
- `new_account`: uploaded within a week of the account being created
- `few_observations`: the account has 5 observations or fewer

None of these is proof; they're reasons to look, and the census is how we find out whether they separate flagged photos from the rest at all. Add `--out census.json` to keep the list of flagged observation ids, with each photo's flags and checks.

It sends at most one request per second, stops at 8,000 requests a day, waits and retries when the API says it's busy, and caches every answer in `./cache`, so running it again costs nothing. That also means a rerun shows the cached answers from the first run, not new observations: delete `./cache` (or point `--cache` at a new folder) to fetch fresh data. If the API or the network fails partway, it prints what it read so far and says where it stopped. No login. Photos that iNaturalist hides while a flag is open stay hidden: the tool never tries to fetch them another way.

## AI-image score

    pip install -r requirements-ai.txt
    python -m inatcheck aiscore PHOTO_DIR

Runs an open AI-image detector on your own computer (same folder layout as `dups`) and lists the photos it rates as likely AI-generated (`--threshold`, default 0.9). `--json` gives every photo's raw score. The default model is [Organika/sdxl-detector](https://huggingface.co/Organika/sdxl-detector) (CC BY-NC 3.0, non-commercial use only); transformers downloads it the first time. `--model` takes any other image-classification model whose labels say which class is AI and which is real, and `--revision` pins a version.

Free detectors like this one are known to flag real photos, and they do worse on generators they weren't trained on. Treat the score as one hint among the others, never as the answer.

## Download photos to check

    python -m inatcheck photos PHOTO_DIR --d1 2026-12-01 --pages 2 --max-photos 200

Fills `PHOTO_DIR/<account id>/<photo id>.jpg` with the photos of the observations a search returns, ready for `dups` and `aiscore`. It takes the same search filters as `census` and `--size` (`small`, `medium` (default, about 500 px), `large`, `original`).

Only photos with a Creative Commons licence are downloaded, and only from iNaturalist's open-data bucket; photos iNaturalist is hiding while a flag is open are skipped, never fetched another way. Same politeness as the census (one request per second, API answers cached), plus a cap on photo data: 1 GB per hour and 5 GB per day, shared between runs and well under iNaturalist's 5 GB / 24 GB limits. Photos already in `PHOTO_DIR` aren't downloaded again, and they count towards `--max-photos`, so a rerun stops where the first run did. Each photo is listed in `PHOTO_DIR/attribution.csv` with its licence, its author line and its observation link, so you can credit it wherever you show it; columns you add to that file (notes, say) are kept on later runs. A photo that's gone or doesn't open as an image is skipped and counted; the run only stops at a cap, when the server stays busy or the network fails, or after 20 such photos in a row.

The newest photos of a long window all come from its last few days. To spread a sample over the whole window, add `--every-days N`: it searches every Nth upload day from `--created-d1` to `--created-d2` on its own (oldest first, `--pages` per day), and `--per-day` caps how many photos each day gives. The summary says how many days it got to and how many photos each one gave.

A few accounts upload a lot, and one observation can hold a dozen photos of the same animal. `--per-account N` and `--per-observation N` cap how many photos any one account or observation gives in a run (photos already in `PHOTO_DIR` count, so a rerun takes the same ones), and the summary says how many accounts and observations the photos came from. `--per-account 5 --per-observation 1` gives a sample no single account can fill.

All of these caps count the photos this run's search turns up. Photos a different search put in the folder earlier aren't counted or thinned out, and `bench` and `aibench` read the whole folder, so start each sample in an empty folder.

## How good is the duplicate finder on my photos?

    python -m inatcheck bench PHOTO_DIR --distractors OTHER_DIR

Takes every photo in `PHOTO_DIR`, makes the kinds of copies people make (re-saved as a low-quality JPEG, shrunk to 240 px, cropped 2 to 20%, framed in white like a screenshot, made grey, mirrored) and counts how often each copy is still found next to its original, with a 95% interval. It also counts how often two different photos end up joined, and lists them: some of those turn out to be real duplicates already in the folder, so look before calling them mistakes. `--distractors` adds photos that shouldn't match anything (other photos of the same species work well). Nothing is written to disk, and `--max-phash` / `--max-dhash` show what looser or tighter thresholds would do.

To get those distractors for a folder `photos` made:

    python -m inatcheck distractors PHOTO_DIR OTHER_DIR --per-taxon 4

It looks up what each photo in `PHOTO_DIR` is identified as (from the observation links in its `attribution.csv`), then downloads up to `--per-taxon` photos of the same taxon into `OTHER_DIR`: one per observation and one per account per taxon, never from an observation in `PHOTO_DIR` or from an account that has a photo of that taxon there (its photos of other taxa are fine). Two photos of the same bird by different people are the hard case for a duplicate finder, which is the point. `--created-d1` / `--created-d2` keep them to the same upload window, and `--per-account` and `--max-photos` cap them like in `photos`. Same politeness, credits file and rules about hidden and unlicensed photos as `photos`. A photo identified only to genus or family gets distractors from anywhere in that group; the summary says how many taxa were species.

It also writes `OTHER_DIR/taxa.csv`, the taxon of every photo in both folders (a distractor gets the taxon it was picked for). Give that to `bench` and it also counts false links only among pairs of photos of the same taxon, with a 95% interval, in all and across accounts. The interval treats every pair as independent, which they aren't quite (each photo sits in several pairs of its taxon, so one look-alike photo can make a few links), so if the links bunch up in a few taxa read it as a bit too narrow:

    python -m inatcheck bench PHOTO_DIR --distractors OTHER_DIR --taxa OTHER_DIR/taxa.csv

That's the number to quote: across all pairs most are a beetle next to a heron, which makes any threshold look safe.

## How often does the AI detector get real photos wrong?

    python -m inatcheck photos ./real --created-d1 2019-01-01 --created-d2 2021-12-31 \
        --every-days 30 --pages 1 --per-day 14 --max-photos 520
    python -m inatcheck aibench ./real

Point it at a folder of photos you know are real (photos uploaded before 2022, when AI image generators weren't common yet, are a fair bet) and it counts how many the detector rates as likely AI anyway, once for the whole photo and once for a centre crop (the middle half of the width and height, `--crop` to change it), with 95% intervals. Crops matter because that's where these detectors tend to go wrong. It also prints how the scores spread out, so you can see what a different `--threshold` would do without running it again. Takes the same `--model` and `--revision` as `aiscore`; nothing is written to disk.

## Run the whole measurement

    pip install -r requirements-ai.txt
    python -m inatcheck eval ./eval-run

Runs everything above in one go, the same way every time, and prints each step's summary:

1. `census` on the newest uploads (`--census-pages`, default 50), saved as `census.json`;
2. a near-duplicate sample: up to 500 photos uploaded September to October 2026, spread over every 3rd day, one per observation and at most 5 per account; then up to 2,000 distractors, a few photos of each sample photo's taxon from other accounts in the same months (`distractors`); then `dups` on the sample and `bench` on the sample with the distractors (`--taxa` included);
3. a detector sample: up to 520 photos uploaded 2019 to 2021, spread over every 30th day with the same caps, then `aibench` on it (`--skip-ai` downloads them without running the detector; the same command without it later adds the detector to that folder, with no new downloads).

The windows and caps are fixed in the code, so two runs measure the same thing; `--q2-photos`, `--q2-distractors`, `--q3-photos` and `--pages-per-day` set the sizes. It wants a new or empty folder (hidden files such as `.DS_Store` don't count), and saves its settings there: run the same command again, with the same `--cache`, and it carries on where it stopped and picks the same photos. A folder filled any other way, or with other settings, is refused. At the default sizes that's at most about 670 API requests (one search per taxon in the sample) and 3,020 photo downloads, each at least a second apart, so expect an hour or more.

## How it works

Each photo gets two 64-bit perceptual hashes (a DCT hash and a difference hash). Two photos count as the same picture when both hashes are close (Hamming distance at most 10 and 12 by default; both are options). Re-encoding, resizing, brightness and grayscale barely move the hashes; small crops move them more, and large crops aren't found by hashes at all. Each photo is also compared flipped left to right, so mirrored copies count too.

## Tests

    pip install -r requirements-dev.txt
    python -m pytest -q

The tests use synthetic images generated from a seed, not real photos.

## Licence

MIT for the code. Photos you download keep their own Creative Commons licences; `attribution.csv` lists each one's licence and author.
