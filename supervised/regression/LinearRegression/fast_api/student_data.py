from pydantic import BaseModel


class StudentClass(BaseModel):
    Hours_Studied: float
    Previous_Scores: float
    Sleep_Hours: float
    Sample_Question_Papers_Practiced: int
    Extracurricular_Activities: int

