# Research notes: telling young deer from does (21 Nov 2026)

Web research on how biologists, hunters and camera-trap studies distinguish
fawns / yearlings from adult does, and what it implies for ohdeer.

## 1. Visual cues used by people

From hunter-education and extension guides (MSU Extension, NY DEC regulations
guide, bowhunter-ed.com, Huntwise) and the training material of Elliott et al. (2023):

| Feature | Fawn (young of the year) | Adult doe |
|---|---|---|
| Spots | present until ~3–4 months (mid-autumn) | none |
| Body | about as long as tall ("square", "briefcase") | longer than tall ("rectangle", "suitcase") |
| Head | round and stubby; buck fawns flat on top, may show "buttons" (pedicels) | long, "bottle-shaped" |
| Snout / face | short nose; eyes and nose look exaggerated, large for the head | longer snout; eyes and nose look proportional |
| Ears | look large relative to the head | look short for the head (older does) |
| Neck | relatively short | relatively long |
| Legs | thin, look long relative to body | fuller hindquarters; legs look proportionally shorter |
| Belly | limited chest depth | older does: sagging belly |
| Behaviour | button bucks often travel alone; fawns follow does, are less cautious | adult does rarely alone; family groups |

All guides stress that **the differences shrink through the season**: "harvest
antlerless deer early, when differences are most noticeable". Size differences
are easiest to see **when a doe and fawn are in the same view**.

## 2. How accurate are people? (camera images)

- **Newbolt & Ditchkoff 2019** (Wildlife Society Bulletin, 726 participants):
  branch-antlered bucks were classified more accurately than does and fawns;
  experience with trail cameras and deer improved accuracy.
- **Elliott et al. 2023** (Wildlife Research; Auburn Deer Lab): post-hunting-
  season images (fawns 6–8 months old, our hardest case). Overall accuracy
  80.5% with training material vs 73.4% without. Fawns that were misclassified
  were 35–47× more likely to be called **does** than bucks. Training made people
  only 1.35× more likely to classify a fawn correctly. Once spots are gone,
  people must rely on "fairly subjective traits like relative body size or body
  proportions". Their guide tells observers to answer **"unknown"** when unsure.
- Our blind test (non-expert, crops only, Oct–May): 19 / 40, chance level.

### How Elliott et al. 2023 tackled it

- **Reliable truth:** captive deer at Auburn with ear tags (known age and sex);
  fawns were the untagged animals (< 10% untagged adults). Cameras 132 cm high,
  bait pile at a fixed 3.66 m, time-lapse every minute: every deer is at about
  the same distance, so relative size is meaningful. Images Feb–Mar (fawns 6–8 months).
- **Training guide** for observers (62 images, 75 deer, online survey of US respondents):
  a table of proportions (head round/stubby vs long/bottle-shaped; eyes and nose
  exaggerated vs proportional; neck short vs long; body square vs rectangle) plus
  rules: spots → fawn; any hard antler → buck; top of head not visible → unknown;
  uncertain → unknown; example images.
- **Result:** overall 73.4% → 80.5% correct; fawns 1.35× more likely correct;
  does unchanged; "unknown" answers 4.8% → 8.5%; biggest gain on spike bucks
  (mistaken for fawns through misinformation).
- **Other strategies they cite:** several independent observers; surveying when
  the classes differ most (earlier in the season: spots, bigger size gap, but
  fawns are detected less often then); modelling known misclassification rates
  into population estimates; automated tools.
- **Their own limitation:** images were shown in random order; in real surveys,
  sequences show the same deer several times from several angles, which would
  likely raise accuracy.

## 3. What Snapshot Wisconsin tells its volunteers

Zooniverse FAQ: "young" = offspring of the year (< 1 year); fawns have spots and
are about as long as tall; adults are rectangular. Volunteers classify the **3
photos of an event** together, count all deer, and tick **"young present"**
when any young is there. So a label describes the event, not necessarily the
deer in a given photo's box, which matches the label/box mismatches we saw.

## 4. Machine learning

- Red deer, Germany (arXiv 2601.15813): age (adult / yearling / juvenile)
  90.7% accuracy from MegaDetector crops, but the authors note experts use
  **other deer in the full image**, which crops remove.
- Buck age from trail cameras (bioRxiv 2025.07.01.662304): bucks only.

## 5. Recovering true size: distance from the camera

Our size test failed because the camera-to-deer distance is unknown. Monocular
depth estimation can estimate it from one photo: on camera-trap images (1–7 m,
daylight), Depth Anything V2 reached a mean absolute error of 0.45 m (arXiv
2510.04723); automated pipelines exist (Haucke et al., arXiv 2105.04244; AUDIT).
Depth Anything V2 **Small is Apache-2.0** (Base/Large are non-commercial).
Untested at night (infrared) and beyond 7 m.

## Implications for ohdeer

1. **Hand-measured proportions**: subjective, angle-dependent, and even trained
   people reach ~75–80% overall; our crop-only blind test was at chance. Not pursued.
2. **"Young present" semantics**: test predicting young when **any** detected
   deer in the photo is young (cheap; existing detections).
3. **Event-level output**: aggregate the photos of one visit (same camera, within
   seconds): deer count, young present. Matches how volunteers and the DNR count.
4. **Metric size via depth** (Depth Anything V2 Small): a possible, uncertain
   experiment for Oct–Dec, when the size difference is still largest.
5. **An "uncertain" age outcome** for October–May, as the camera-survey literature recommends.

## Sources

- MSU Extension, Hunter's guide to aging and judging live white-tailed deer: https://extension.msstate.edu/publications/hunters-guide-aging-and-judging-live-white-tailed-deer-the-southeast
- NY hunting regulations, Doe or fawn?: https://www.eregulations.com/newyork/hunting/doe-or-fawn
- Huntwise, Doe vs button buck: https://huntwise.com/field-guide/deer/doe-vs-button-buck-how-to-know-the-difference-before-the-shot
- Elliott et al. 2023, Wildlife Research: https://deerlab.auburn.edu/files/2024/02/2023-Wildlife-Research-Elliott-et-al.-ISSUE-7-a8e70824f0db5d43.pdf
- Newbolt & Ditchkoff 2019, Wildlife Society Bulletin: https://deerlab.auburn.edu/files/2019/09/Newbolt_et_al-2019-Wildlife_Society_Bulletin.pdf
- Snapshot Wisconsin FAQ (Zooniverse): https://www.zooniverse.org/projects/zooniverse/snapshot-wisconsin/about/faq
- eMammal deer ID guide: https://emammal.si.edu/sites/default/files/2024-06/ft-deer_id_guide_0.pdf
- Red deer ML pipeline: https://arxiv.org/html/2601.15813
- Buck age classification: https://www.biorxiv.org/content/10.1101/2025.07.01.662304.full.pdf
- Depth estimation benchmark on camera traps: https://arxiv.org/html/2510.04723v1
- Haucke et al., distance estimation: https://arxiv.org/abs/2105.04244v2
- Depth Anything V2 (licences): https://github.com/DepthAnything/Depth-Anything-V2
