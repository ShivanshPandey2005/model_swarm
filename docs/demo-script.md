# Demo (5 minutes or less)

## The generated video

[`docs/demo/demo.mp4`](demo/demo.mp4) runs 79 s at 1280×720 and is rebuilt with `python scripts/make_demo_video.py`.
Every scene comes from a real run of a held-out photo through the trained swarm:
- Child 1 YOLO26n, then Child 2 distilled DINOv2-small with FAISS, then the orchestrator, then Child 3 policy.
- It uses `review.model_demo.run_demo_frame`, the same code as the dashboard's Model Demo tab.

The cases are picked by outcome, not edited. Still frames are in `docs/demo/scene_*.jpg`.

| Scene | Photo | What happens |
|---|---|---|
| Normal | `8f9d070358325f77` (boot) | Matched `PPE-BOT` at similarity 0.576. Child 3 logs a partial receipt; order `PO-DISTILL-BOT-1` goes from 0 to 1 received |
| Low confidence | `19c9b309c8709868` (lamp) | Best similarity 0.315 < 0.3935. Treated as unknown; Child 3 is not called; escalated to a human |
| Unknown | `a3f411c71003a34a` | Object not in the catalogue, below threshold, escalated |
| Failure | `afd7b94fad92003a` (astronaut helmet) | Matched `IND-AUT` at 0.566, above threshold. The policy logs a receipt against the wrong order |
| Robustness | — | Zero-byte frame (Child 1 raises), `exec_sql` tool rejected, an injected order note ignored, database down → escalate |
| Summary | all 30 | Actions log 10 / alert 5 / escalate 12 / ignore 3; unknowns escalated 6/6; known parts acted on 15/24 |

The video has captions, not a voice-over.

## Live recording shot list (recommended for submission)

1. **0:00-0:40 Setup.** Show `make up-laptop`, `docker compose ps` and `deploy/verify_models.py`. Point out the model
   sizes: parent 2.13B params; children 2.6M, 21.8M and 134.5M params.
2. **0:40-2:00 Normal and low-confidence cases.** In `review/app.py`, open the Model Demo tab and run the boot photo,
   then the lamp photo. Show the boxes, the similarity against the threshold, the Child 3 JSON and the order row
   changing.
3. **2:00-2:45 Unknown and failure cases.** Run the unknown photo, then the astronaut photo, and say plainly that the
   astronaut is a wrong acceptance.
4. **2:45-3:30 Child 3 LoRA.** Switch the Child 3 backend to "LoRA (SmolLM2-135M)" and run the boot photo again: the
   same decision, about 1.1 s slower. Then run `pytest child3_action -k injection` or
   `python -m eval.failure_tests`.
5. **3:30-4:15 Live Docker.** Show `make logs` streaming decisions, then
   `docker exec deploy-postgres-1 psql -U swarm_admin swarm -c "select * from orders"`.
6. **4:15-5:00 Numbers and plan.** Show [EVALUATION_REPORT.md](EVALUATION_REPORT.md) and
   [next-90-days.md](next-90-days.md).
