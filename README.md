Final Project
Improving the detection of unanswerable questions in SQuAD2.0

Introduction
The goal of this project is to build an extractive question answering system for the SQuAD 2.0 dataset.
In SQuAD 2.0, not every question has an answer in the context, so the system must decide when to return an answer and when to return NO ANSWER.
The main challenge in this task is avoiding false answers. A system that always returns an answer may look good on answerable questions, but will perform poorly on unanswerable ones.
For this reason, the focus of this work is on building a conservative system that prefers NO ANSWER when the evidence is weak.
Solution Overview
The final solution is a multi-stage pipeline that combines different techniques.
First, the context is reduced to a smaller and more relevant part. The original context is split into sentences, and only the sentences that are most related to the question are kept. This helps reduce noise and makes the models more reliable.
Next, an extractive QA model (deepset/roberta-base-squad2) is applied to the selected context. This model returns an answer span and a confidence score, and it also supports questions with no answer.
To avoid incorrect answers, a large set of rules is applied. These rules check if the answer:
•	matches the type of the question (for example, year or number questions)
•	contains important keywords or entities from the question
•	is not just a copy of the question itself
•	is supported by a relevant sentence in the context
If the extractive model is not confident enough, a large language model (LLaMA) is used as a fallback. The LLM is strictly limited to extractive behavior. It is allowed to return only a span from the context or NO ANSWER.
All LLM outputs are aligned back to the original context and checked using the same rules.

Design Choices and Experiments
What Worked Well
•	Strong abstention rules
Many errors in SQuAD 2.0 come from answers that look correct but are not actually supported.
The abstention rules helped reduce these false positives, especially for questions with years, numbers, or specific conditions.
•	Context selection
Using only the most relevant sentences improved accuracy and reduced mistakes caused by unrelated parts of the context.
•	Lexical checks instead of score only
In some cases, the QA model gave the correct answer but with a very low confidence score.
Checking lexical overlap between the question and the supporting sentence helped keep these correct answers.
•	Using the LLM only as a backup
The LLM improved results in difficult cases, while the strict rules prevented hallucinated answers.
What Did Not Work Well
•	Free-form LLM answers
Allowing the LLM to answer freely caused hallucinations and non-extractive outputs.
This approach was removed early in the development.
•	Relying only on model confidence
The QA confidence score alone was not enough to decide whether an answer is correct, especially for no-answer questions.
•	Very short answers
Short answers without strong context support were often incorrect and had to be filtered out.
Final Results
The system was evaluated on the provided 1000-example SQuAD 2.0 development sample.

Final scores:
•	Exact Match: ~62
•	F1 Score: ~65
•	F1 (Has Answer): ~72
•	F1 (No Answer): ~57



The system performs better on answerable questions than on unanswerable ones. This behavior is expected, since the system is designed to be conservative and prefers avoiding false answers over maximizing recall.
The full evaluation on 1000 examples took about 66 minutes on CPU.
A smaller run on 50 examples took about 3 minutes on CPU .
Error Analysis
These error patterns were identified by manually inspecting a subset of the model outputs from the evaluation run. After reviewing incorrect predictions, several common error types were identified.
False NO ANSWER
In some cases, the correct answer exists in the context, but the system returns NO ANSWER.
A common reason is that the answer appears inside a long or complex sentence, where the relevant information is mixed with additional details.
For example, in a question asking in which year a specific event occurred, the year appears in the middle of a long descriptive sentence that also mentions other time periods.
Although the year is present, the system rejects the span because the surrounding sentence does not clearly isolate the answer.
Another frequent case involves paraphrasing.
For instance, the question may ask “When did X begin?”, while the context states “X was first introduced in …”.
Even though the information is correct, the lexical overlap between the question and the supporting sentence is weak, causing the abstention rules to reject the answer.
Finally, some false NO ANSWER cases are caused by overly strict guardrails.
In a few examples, the extractive QA model finds the correct span, but the confidence score is low and the lexical support check fails, leading the system to abstain.
False Answers
In other cases, the system returns an answer even though the correct output should be NO ANSWER.
One common pattern involves numbers or dates that are present in the context but refer to a different entity.
For example, a question may ask about the population of a specific city, while the context contains population numbers for nearby regions or a different year.
The system sometimes aligns to the wrong number due to surface similarity.
Another source of errors comes from missing qualifiers.
In several cases, the question includes words such as “only”, “required”, or “dependent”, but the supporting sentence does not contain the same constraint.
Even though the answer span looks plausible, it does not fully satisfy the question, leading to an incorrect answer.
A small number of errors are caused by fuzzy span alignment.
When the LLM fallback generates a short answer that is similar to a phrase in the context, fuzzy matching may align it to a nearby but incorrect span, especially when multiple similar entities are mentioned.
Easy vs. Difficult Cases
Easy Cases
•	Questions asking for names, locations, or explicit dates, where the answer appears clearly in a single sentence.
•	Questions where the key terms in the question appear directly next to the answer in the context.
•	Entity-based questions such as “Who founded …” or “Where is … located”.
Difficult Cases
•	Unanswerable questions that still share many keywords with the context.
•	Questions involving negation or exceptions, such as “Which of the following is not …”.
•	Numerical questions where multiple numbers appear in the context but only one is relevant.
•	Questions that seem to require external knowledge rather than information explicitly stated in the passage.
Conclusion
This project shows that solving SQuAD 2.0 requires more than just a strong QA model.
A reliable system must carefully decide when not to answer.
By combining extractive QA, context selection, and strict abstention rules, the final system achieves good results while avoiding many false positives.

