import cv2
import os
import csv
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# ----------------------------
# LOAD INSIGHTFACE MODEL
# ----------------------------
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=-1)

# ----------------------------
# LOAD REGISTERED STUDENTS
# ----------------------------
path = "images"

known_embeddings = []
student_names = []

for file in os.listdir(path):

    img_path = os.path.join(path, file)

    img = cv2.imread(img_path)

    if img is None:
        continue

    faces = app.get(img)

    if len(faces) > 0:

        known_embeddings.append(
            faces[0].embedding
        )

        student_names.append(
            os.path.splitext(file)[0].upper()
        )

print("Registered Students:")
print(student_names)

# ----------------------------
# READ CLASSROOM IMAGE
# ----------------------------
classroom = cv2.imread("classroom.jpeg")

if classroom is None:
    print("classroom.jpeg not found")
    exit()

# ----------------------------
# DETECT FACES IN CLASSROOM
# ----------------------------
faces = app.get(classroom)

present_students = set()

for face in faces:

    embedding = face.embedding

    similarities = []

    for known_embedding in known_embeddings:

        similarity = np.dot(
            embedding,
            known_embedding
        ) / (
            np.linalg.norm(embedding)
            * np.linalg.norm(known_embedding)
        )

        similarities.append(similarity)

    if len(similarities) == 0:
        continue

    best_match = np.argmax(similarities)
    best_score = similarities[best_match]

    # Matching threshold
    if best_score > 0.50:

        name = student_names[best_match]

        present_students.add(name)

        box = face.bbox.astype(int)

        cv2.rectangle(
            classroom,
            (box[0], box[1]),
            (box[2], box[3]),
            (0, 255, 0),
            2
        )

        cv2.putText(
            classroom,
            name,
            (box[0], box[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

# ----------------------------
# GENERATE ATTENDANCE CSV
# ----------------------------
today = datetime.now().strftime("%Y-%m-%d")

with open(
    "attendance.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["Name", "Date", "Status"]
    )

    for student in student_names:

        status = (
            "Present"
            if student in present_students
            else "Absent"
        )

        writer.writerow(
            [
                student,
                today,
                status
            ]
        )

print("\nAttendance Generated Successfully\n")

# ----------------------------
# DISPLAY RESULTS
# ----------------------------
for student in student_names:

    if student in present_students:
        print(f"{student} -> Present")
    else:
        print(f"{student} -> Absent")

cv2.imshow(
    "Attendance Result",
    classroom
)

cv2.waitKey(0)
cv2.destroyAllWindows()