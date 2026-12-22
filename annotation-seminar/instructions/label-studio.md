# Label Studio with a live CPU model

Run the following from the course repository in Bash. Download the model files and start both Docker Compose services. The shared Compose network gives Label Studio access to the inference service at `http://sentiment:9090`. The local Compose file sets `ML_BLOCK_LOCAL_IP=false` so Label Studio accepts an ML backend inside that network. Label Studio binds to loopback and the model service has no host-published port.

```bash
seminar_dir="$(cd annotation-seminar && pwd)"
export UV_CACHE_DIR="$seminar_dir/.runtime/uv-cache"
bash "$seminar_dir/scripts/download_models.sh"

label_studio_compose() {
  COMPOSE_DISABLE_ENV_FILE=1 docker compose -p mlops-annotation \
    -f "$seminar_dir/label_studio/compose.yml" "$@"
}
label_studio_compose up --build --wait --wait-timeout 120
label_studio_compose ps
```

When Compose reports both services healthy, open [Label Studio](http://localhost:8081/) and create a local account. For the first project, open **Settings → Labeling Interface**, switch to the code editor, and paste `label_studio/sentiment.xml`. Import `label_studio/reviews.json` through the Data Manager.

1. Open **Settings → Model → Connect Model**. Enter a name such as `RoBERTa CPU`, set the URL to `http://sentiment:9090`, and use **No Authentication** on the private Compose network. Keep **Interactive preannotations** off for this text classifier, which predicts one label per task.
2. In the Data Manager select one or several tasks, then open the selection menu at the top left (for example, **1 Task**) and choose **Retrieve Predictions**. Select this model as the prediction source in the project's annotation settings if needed. The **Live Predictions** switch in those settings requests predictions when tasks are opened. Check the model appears as connected and inspect one proposed label in the annotation UI. Use `label_studio_compose logs sentiment` to see the live `POST /predict` request.
3. Change review 6's label from `negative` to `neutral` under the demo rubric and submit it. Export **JSON** from the Data Manager and inspect `data.review_id`, the submitted choice, and its `origin` in `annotations[].result[]`. The export lists IDs in `predictions`. The annotation's `parent_prediction` field links the submission to one of those IDs.
4. Create a second project for pairwise evaluation. Paste `label_studio/pairwise.xml` in the code editor and import `label_studio/support_pairs.json`. Open the app-crash pair and submit candidate A.

For a standalone rehearsal of the backend, run `uv run --script "$seminar_dir/scripts/label_studio_backend.py"` and check `curl -fsS http://127.0.0.1:9090/health` in another terminal. If you need the static fallback, run only `label_studio_compose up --wait --wait-timeout 120 studio` and import `reviews_with_predictions.json` into a fresh project configured with `sentiment.xml`.

[Connect an ML backend](https://github.com/HumanSignal/label-studio/blob/1.23.2/docs/source/guide/ml.md) · [Prediction import format](https://github.com/HumanSignal/label-studio/blob/1.23.2/docs/source/guide/predictions.md)

## Stop

Run `label_studio_compose stop`.
