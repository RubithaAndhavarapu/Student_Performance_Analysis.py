import pandas as pd

data = pd.read_csv("student_data.csv")

print(data.head())

X = data[['StudyHours', 'Attendance', 'PreviousMarks']]
y = data['FinalMarks']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)


predictions = model.predict(X_test)

print(predictions)


from sklearn.metrics import r2_score

score = r2_score(y_test, predictions)

print("Accuracy:", score)


study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance Percentage: "))
previous_marks = float(input("Enter Previous Marks: "))

result = model.predict([[study_hours, attendance, previous_marks]])

print("Predicted Final Marks:", result[0])
