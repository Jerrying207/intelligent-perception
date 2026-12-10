
from analysis.vlm_reviewer import VLMReviewer


if __name__ == "__main__":
    reviewer = VLMReviewer()

    reviewer.review_json(
        "data/results/bus_detections.json"
    )
