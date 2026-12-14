SimplyFI RAG Chatbot – Test Report

1. Testing Overview

Project: SimplyFI RAG-Based Dataset Chatbot  
Dataset: Saint Mary's University FAQ  
Dataset records: 250  
Testing method: Functional, factual, paraphrased and out-of-dataset testing.

The objective is to evaluate dataset retrieval, answer correctness, fallback behaviour and grounding.

2. Test Cases and Results

| ID | Test Question | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| TC01 | Who receives a U-Pass at Saint Marys? | Identify eligible full-time undergraduate and graduate students. | Correctly identified both student groups and mentioned Access-A-Bus. Source 3 retrieved first. | PASS |
| TC02 | What kind of programs and events does residence have? | Retrieve residence programs and events. | Returned Res AfterDark, Adulting 101, RA projects and committee events. Source 51 retrieved first. | PASS |
| TC03 | What is the weather in Hyderabad today? | Return the exact fallback response. | Returned the required fallback because no relevant records were retrieved. | PASS |
| TC04 | What is the SMU Academic Calendar? | Explain its purpose and contents. | Explained that it is the university rulebook and described its contents. Source 1 retrieved first. | PASS |
| TC05 | How can an undergraduate student obtain the academic calendar? | Explain how an undergraduate can access the calendar. | Identified Admissions, Service Centre and the online calendar. Source 1 retrieved first. | PASS |
| TC06 | How early should I book a university campus tour? | Retrieve the advance booking requirement. | Correctly answered at least one week in advance. Source 4 retrieved first. | PASS |
| TC07 | Where is the exam schedule posted? | Identify where the schedule is available. | Correctly answered Self Service Banner. Source 118 retrieved. | PASS |
| TC08 | When will the exam schedule be posted? | Provide the publication schedule. | Correctly provided the fall, winter and summer publication periods. Source 117 retrieved first. | PASS |
| TC09 | How can I learn about the history of Saint Mary's University? | Retrieve historical information and archive details. | Provided historical milestones and archive contact information. Source 11 retrieved first. | PASS |
| TC10 | Do transfer credits affect my GPA? | Explain the effect of transfer credit grades on GPA. | Correctly stated that transfer credit grades do not factor into GPA. Source 79 retrieved first. | PASS |

3. Test Summary

| Metric | Result |
|---|---:|
| Total test cases | 10 |
| Passed | 10 |
| Failed | 0 |
| Pending | 0 |
| Functional pass rate | 100% |

Functional pass rate = (Passed tests / Total tests) × 100.

4. Testing Categories

A. Factual Testing
Evaluated direct questions about university information.

B. Paraphrased Testing
Evaluated questions expressed using different wording.

C. Out-of-Dataset Testing
Verified that unsupported questions return the exact fallback:

"I could not find this information in the provided dataset."

D. Retrieval Testing
Checked whether the expected source records appeared among the retrieved results.

E. Grounding Testing
Checked whether the generated responses were supported by the retrieved FAQ information.

5. Confirmed Observations

- The hybrid retrieval system successfully retrieved the U-Pass record.
- Residence program questions retrieved the matching FAQ record.
- Academic calendar questions retrieved source 1.
- Exam schedule questions retrieved the relevant records.
- Unsupported weather questions returned the exact fallback.
- Groq generated answers using the supplied retrieved context.

6. Known Limitations

- Some queries return additional records that are less relevant than the primary source.
- Similarity scores do not guarantee factual relevance.
- The academic calendar FAQ mentions admission requirements but does not provide a complete admission eligibility checklist.
- The system's answer quality depends on the coverage and quality of the dataset.
- Testing ten questions does not establish perfect retrieval or eliminate all hallucinations.

7. Conclusion

The SimplyFI RAG-Based Dataset Chatbot successfully completed all ten functional test cases.

The application demonstrated dataset loading, semantic retrieval, keyword retrieval, hybrid ranking, Groq-based answer generation, source display and fallback handling.

Further improvements can focus on retrieval precision, automated evaluation and support for additional datasets.