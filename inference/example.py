"""A detector for the synthetic red square in the bundled example only."""


def predict(frames, inputs):
    centers = []
    for _, image in frames:
        red = image.getchannel("R").point(lambda value: 255 if value > 160 else 0)
        left, _, right, _ = red.getbbox()
        centers.append((left + right) / 2)
    if inputs["question_type"] == "MCQ":
        return "A" if centers[-1] < image.width / 2 else "B"
    direction = "right" if centers[-1] > centers[0] else "left"
    return f"The red square moved to the {direction}."
