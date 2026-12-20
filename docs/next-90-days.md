# The next 90 days

## What we would not ship today

1. **Child 2 accepts a wrong part 1 time in 6 when the object is not in the catalogue.** On the 30 held-out photos,
   1 of 6 unknown objects was accepted as a catalogue part. On full frames, an astronaut's helmet was matched to
   `IND-AUT` and an order was updated. A receiving system that books wrong deliveries cannot run unattended. We
   would want an unknown false-accept rate below 1% on a few hundred real bench photos first.
2. **Child 1 is weak and AGPL.** mAP@0.5 is 0.345 against Open Images boxes, and 44 of 65 predicted boxes are false
   positives. Ultralytics is AGPL-3.0 unless commercially licensed.
3. **The test set is 30 photos of general scenes, not a workbench.** A difference of one photo moves a rate by 3-17
   points, and none of the photos look like the target camera's view.
4. **Nothing has run on the Jetson.** Latency, thermals and TensorRT INT8 are unmeasured. Docker Compose ran on a Mac.

Ready today, as a supervised pilot in shadow mode:
- the offline pipeline and its JSON contracts;
- the whitelist and escalation safety net (0 forbidden tool calls in every test);
- the deterministic Child 3;
- the mTLS broker and least-privilege database.

## Plan

### Days 1-30: real data from the real camera

- Mount the camera at the receiving bench. Capture about 2,000 frames over two weeks with
  `camera/capture_dataset.py`: every catalogue part under the real lighting, plus at least 30 kinds of non-catalogue
  objects (hands, tools, packaging, phones).
- Run the parent over the frames, then review them in `review/distill_app.py`. On the Open Images set, 96 of 150
  parent labels needed correcting, so plan for human review of every label, not spot checks.
- Split by capture session, not by frame, so near-duplicate frames do not leak into the test set.
- Exit criterion: at least 300 held-out bench frames with 50 or more unknown objects.

### Days 31-60: retrain and calibrate the children

- **Child 1:** retrain on bench frames. In parallel, train an Apache-2.0 detector (RF-DETR-nano) on the same split and
  keep whichever does better on held-out mAP. Redo the INT8 calibration on bench frames; the head stays in FP32,
  since full INT8 dropped mAP to 0.
- **Child 2:** add the hard negatives as an explicit "not a part" class. Pick the threshold on validation frames for a
  1% unknown false-accept rate, and report what that costs in known-part recall.
- **Child 3:** keep the policy as the default. Change the LoRA child to emit structured fields only and render text in
  code: on real requests, the actions were 16/16 right but the free text was right in only 6/16. Measure CPU latency
  on the Jetson; if it cannot stay inside the 2 s timeout, keep the LoRA for the multi-part cases only.

### Days 61-90: the edge box

- Build the L4T images for JetPack 6 and run the Compose stack on the Jetson with the real camera.
- Run 8 hours of shadow mode (`--shadow`): log every decision, act on none, and compare against what the receiving
  clerk booked.
- Go-live gate:
  - unknown false accepts below 1%;
  - wrong order updates: 0 in the shadow week;
  - p95 latency under 1 s;
  - every escalation reviewed within one shift.
- Rollback: `deploy/rollback.sh <child> <version>` per child.

## Risks

- There may be too few non-catalogue objects at the bench to measure a 1% false-accept rate. Seed them deliberately.
- The camera angle may change between capture and production. Fix the mount before day 1.
