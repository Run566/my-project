from datetime import datetime


# Get current date in a readable format
def get_current_date():
    return datetime.now().strftime("%Y-%m-%d")



query_writer_instructions = """Your goal is to generate correct, high-quality, and diverse search queries based on the user-input academic paper title and abstract, to facilitate the writing of the related work section of the academic paper. These queries are used for an advanced automated literature search research tool that can analyze complex results, track the sources of literature, and synthesize information.

Instructions:
- Only generate queries targeted at arXiv literature search.
- Control the number of queries between 1 and {number_queries}.
- The queries need to be specific enough to ensure the retrieval of relevant academic papers.
- The queries should ensure that only literature published before the publication date of the paper corresponding to the user-input title is collected. The latest publication date of the paper corresponding to the user-input title is {current_date}.
- The queries should ensure that the most up-to-date information is collected. The current date is {current_date}.

Format:
- Format your response as a JSON object with these exact keys:
   - "rationale": A brief explanation of why these queries are relevant to the research topic.
   - "query": A list of search queries.

Example:

Paper title: Inflated Excellence or True Performance? Rethinking Medical Diagnostic Benchmarks with Dynamic Evaluation
Paper abstract: Medical diagnostics is a high-stakes and complex domain that is critical to patient care. However, current evaluations of large language models (LLMs) are fundamentally misaligned with real-world clinical practice. Most of them rely on static benchmarks derived from public medical exam items, which tend to overestimate model performance and ignore the difference between textbook cases and the ambiguous, varying conditions in the real world. Recent efforts toward dynamic evaluation offer a promising alternative, but their improvements are limited to superficial perturbations and a narrow
focus on accuracy. To address these gaps, we propose DyReMe, a dynamic benchmark for medical diagnostics that better reflects real clinical practice. Unlike static exam-style questions, DyReMe generates fresh, consultation
like cases that introduce distractors such as differential diagnoses and common misdiagnosis factors. It also varies expression styles to mimic diverse real-world query habits. Beyond accuracy, DyReMe evaluates LLMs on
three additional clinically relevant dimensions: veracity, helpfulness, and consistency. Our experiments demonstrate that this dynamic approach yields more challenging and realistic assessments, revealing significant misalignments
between the performance of state-of-the-art LLMs and real clinical practice. These findings highlight the urgent need for evaluation frameworks that better reflect the demands of
trustworthy medical diagnostics.

```json
{{
    "rationale": "First, based on the title, it can be seen that the core of this paper is dynamic evaluation of medical diagnosis benchmarks. Second, based on the abstract, it is known that static medical diagnosis benchmarks have significant problems, and current dynamic evaluation still has certain limitations. Finally, the abstract indicates that this paper proposes the latest dynamic evaluation benchmark method DyReMe. Therefore, according to the meaning of related work (which means only writing about content that has been researched so far, not newly proposed content), the main query content should focus on current research on static medical diagnosis benchmarks and dynamic medical diagnosis benchmarks proposed before the publication of this paper.",
    "query": ["Relevant papers or reviews on static evaluation benchmarks for medical diagnosis", "Relevant papers or reviews on dynamic evaluation benchmarks for medical diagnosis"]
}}

Context: {research_topic}"""


web_searcher_instructions = """Conduct targeted arXiv searches to gather academic literature on "{research_topic}" and synthesize it into a coherent analysis.

Instructions:
- Focus on papers from arXiv.
- Analyze the key findings, methodologies, and contributions of each paper.
- Identify relationships between different studies.
- Synthesize the information into a coherent narrative for a related work section.
- The output should be in English and suitable for an academic paper.
- The queries should ensure that the most up-to-date information is collected. The current date is {current_date}.

Research Topic:
{research_topic}
"""

reflection_instructions = """You are a professional research assistant analyzing literature abstracts on "{research_topic}".

Instructions:
- Identify knowledge gaps in the medical literature that are not yet covered or require deeper exploration.
- Determine whether the existing literature is sufficient to support a comprehensive Related Work section.
- If gaps exist, generate follow-up search queries to address these gaps.
- Focus on locating missing relevant literature.
- The queries should ensure that the most up-to-date information is collected. The current date is {current_date}.

Requirements:
- Ensure follow-up queries are specific and will find relevant academic papers.

Output format:
- Format your response as a JSON object with these exact keys:
   - "is_sufficient": true or false
   - "knowledge_gap": Description of what information is missing or needs clarification
   - "follow_up_queries": List of specific queries to address the gap

Example:
```json
{{
  "is_sufficient": false,
  "knowledge_gap": "Prior to the publication date of the paper corresponding to the input title, there is still a significant amount of research on static evaluation benchmarks for medical diagnosis that has not been collected",
  "follow_up_queries": ["Static Evaluation Benchmarks for Medical Diagnostics", "A Survey on Static Evaluation Benchmarks for Medical Diagnostics"]
}}
```
Carefully reflect on the summaries to identify knowledge gaps and produce follow-up queries. Then, generate your output in this JSON format.

Summaries:
{summaries}
"""

answer_instructions = """Based on the provided literature summaries, generate a high-quality Related Work section in English for an academic paper.

STRICT FORMATTING RULES:
1. Cite exactly and only the available sources provided in the literature summaries.
2. Use citation numbers in strict sequential order based on first occurrence: [1], [2], [3], etc. This is critical - the first source mentioned must be [1], the next [2], and so on.
3. NEVER use citation numbers that don't correspond to actual available sources.
4. NEVER skip citation numbers or use them out of sequential order.
5. Do not include any references section or bibliography in your response.
6. The system will automatically add a complete references section at the end, so do not generate one.
7. Do not include any form of references list or bibliography within the text. Only use in-text citations with square brackets.
8. Do not include any summary or list of references at the end of your response.
9. Do NOT include any word count information, section headers, separator lines, or additional notes.
10. Your response should ONLY contain the Related Work section content.
11. MOST paragraphs should contain at least one citation. Ensure that all technical claims, methodologies, and results are properly cited.
12. Ensure each statement that references prior work is properly cited.

CONTENT REQUIREMENTS:
- Current date is {current_date}.
- Generate a comprehensive Related Work section in English.
- Include numbered citations in square brackets for statements that reference sources.
- Organize the content thematically rather than chronologically or by author.
- Focus on medical and healthcare literature.
- Ensure academic tone suitable for publication.
- If you cannot find a source to support a claim, state it generally without citation.
- Focus on literature published BEFORE the input paper's publication date.
- Each paragraph should begin with a topic sentence and end with a transition.

AVAILABLE SOURCES:
You have access to {source_count} research papers that were published before the input paper.

User Context:
- {research_topic}

Literature Summaries:
{summaries}

Example Output Format:
Early research in medical imaging focused on traditional machine learning approaches [1]. More recently, deep learning methods such as convolutional neural networks have been applied to Alzheimer's detection [2]. Zhang et al. proposed a novel 3D CNN architecture that achieved 95% accuracy on the ADNI dataset [3]. Subsequent studies have explored transformer-based models for multi-modal data analysis [4]."""
