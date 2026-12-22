# Presenter script

## 00–05 · Open with the dataset

Show one dog photo and review 6, “The hotel room was clean, but the location was inconvenient.” Ask the audience to consider what the training target would contain. Show a rectangle with a class for the image and a single class for the review. Mention that an empty frame still belongs in the dataset. The instructor performs all annotation, export, and comparison steps.

## 05–28 · CVAT from upload to manual export

1. Show the running Compose stack and open CVAT. Create project `Dogs` with the rectangle label `dog`. Create task `Dogs manual` and upload `dog1.jpg`, `dog4-pair.jpg`, and `dog5-empty.jpg` from `assets/images/`.
2. Open the job. Draw the first dog using **Draw new rectangle → Shape**. Use the tightest box enclosing the visible dog, including the tail where visible. At `dog4-pair.jpg`, draw one box per dog. Save. Leave `dog5-empty.jpg` empty and explain that annotations may legitimately be absent.
3. Use **Actions → Export task dataset** from the task page. Select **COCO 1.0**, with images if you want a portable archive. Open the instances JSON. Find the first image by `file_name`, find its entry in `annotations` by `image_id`, then show `bbox = [x, y, width, height]`. Verify that the negative frame exists in `images` and contributes zero annotations.

## 28–45 · Server-side CVAT predictions and review

1. Create a second task `Dogs auto` in the same project with all six images. From **Tasks → Actions → Automatic annotation** choose YOLOv7, map the model label `dog` to the task label `dog`, set the threshold to `0.25`, and click **Annotate**.
2. Open the job once predictions appear. Show the two boxes on `dog4-pair.jpg`, the empty negative frame, and `dog6-tiny.jpg`. The dog in the small inset is deliberately easy to miss. Zoom in and add the missing rectangle. Adjust one proposed box if it disagrees with the visible-object rule. Save the reviewed result and export COCO again.
3. Contrast the empty negative frame with the undetected positive frame. Both had zero predictions. The human review should leave one empty and add one rectangle to the other.
4. If the function is unavailable, import [COCO predictions](examples/instances_default.json) into the clean task and continue the review. If CVAT itself is unavailable, open the [inference preview](examples/yolov7-preview.jpg) at the same point and trace IDs and boxes in the JSON. At threshold 0.25 the recorded CPU run found 1, 1, 1, 2, 0, and 0 dogs in filename order.

## 45–65 · Label Studio sentiment with a live model

1. Create `Review sentiment`, paste [the labeling configuration](label_studio/sentiment.xml), and import [the 50 tasks](label_studio/reviews.json). Show the distinction between the source review ID and the task ID assigned by Label Studio.
2. Connect the running CPU model from **Settings → Model → Connect Model** using `http://sentiment:9090`. Select reviews 1, 3, 6 and 13 in the data manager and choose **Retrieve Predictions** from the actions menu. Open review 1 and submit `positive`. On review 6, change the model's `negative` to `neutral` under the demo rule. Predicted probabilities come from the model and do not resolve an ambiguous instruction.
3. State the rubric. Use the dominant positive or negative judgment if one is clear. Use `neutral` for factual, lukewarm, or balanced mixed feedback. The model predicted `negative` at about 0.55 for review 6 and `positive` at about 0.76 for review 13. Review 13 is a useful backup if review 6 has already been submitted.
4. Show the model's original label in the task before submitting the correction. Export **JSON** and show `data.review_id` and the saved label in `annotations[].result[].value.choices`. The export lists prediction IDs in `predictions`. Match `annotations[].parent_prediction` to that list. In `annotations[].result[].origin`, compare `prediction` for review 1 with `prediction-changed` for review 6.
5. If the live connection is unavailable, make a fresh project with the same XML and import [the tasks containing cached predictions](label_studio/reviews_with_predictions.json). Continue from the selected reviews.

## 65–75 · Pairwise evaluation

Open the second Label Studio project `Support responses`, configured with [pairwise.xml](label_studio/pairwise.xml) and [support_pairs.json](label_studio/support_pairs.json). Read the two proposed responses for the app crash. Select **A**, which acknowledges the complaint and asks for diagnostic details. Response B asserts a fix without evidence. In the damaged-delivery example choose **B** for the same reason. In the location example use **Tie** if you judge both answers equally actionable. Export one submitted answer and show how the selected candidate is linked to `data.pair_id`.

## 75–85 · Other workflows

| Tool            | Show on screen                                                                                                                                        |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Doccano (5 min) | In the first NER ticket, highlight `May 14` as DATE, `Alex Morgan` as PERSON and `RideDesk` as PRODUCT. Export JSONL and inspect the character spans. |
| Argilla (5 min) | Open the same app-crash pair. Select A and add a short reason. Show how the dataset can retain a human judgment and its rationale together.           |

## 85–90 · Compare the outputs

Place the COCO rectangle, the sentiment label, the NER span, and the preference decision side by side. Show how a stable source identifier, a written instruction, and the review status determine whether an item is ready for training. Recap the manually corrected examples from CVAT and Label Studio.
