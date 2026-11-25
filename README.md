# 🔬 Scientific Paper RAG Chatbot

A sophisticated Retrieval-Augmented Generation (RAG) chatbot specifically designed for analyzing scientific papers. Features section-level semantic querying and rank-based re-weighting for improved factual accuracy.

## ✨ Key Features

- **📑 Section-Level Semantic Querying**: Automatically detects and extracts scientific paper sections (Abstract, Introduction, Methods, Results, Discussion, Conclusion, etc.)
- **🎯 Rank-Based Re-weighting**: Implements intelligent weighting of retrieved chunks based on relevance ranking, prioritizing the most pertinent information
- **🧠 Hybrid retrieval**: Combines sentence-transformer embeddings with BM25, then merges the two rankings with reciprocal rank fusion so both paraphrases and exact terms, names, and numbers can surface
- **🧠 Advanced Semantic Embeddings**: Uses sentence transformers (all-MiniLM-L6-v2) for the dense half of that search
- **🔍 Section Filtering**: Query specific sections of the paper or search across all sections
- **📊 Source Attribution**: Displays which sections were used to generate answers with relevance scores
- **🎨 Modern UI**: Clean, intuitive Streamlit interface with visualization of retrieval details

## 🏗️ Architecture

### Core Components

1. **embedding_utils.py**: Document processing and intelligent retrieval
   - PDF text extraction with page tracking
   - Scientific paper section detection using regex patterns
   - Semantic chunking with section preservation
   - FAISS vector indexing with cosine similarity
   - Rank-based re-weighting algorithm

2. **generator.py**: Context-aware response generation
   - Weighted chunk integration with section context
   - GPT-4 powered responses with scientific reasoning
   - Temperature-controlled output for factual accuracy
   - Automatic source citation

3. **app.py**: Interactive web interface
   - Real-time section detection and statistics
   - Configurable retrieval parameters
   - Visual display of chunk rankings and relevance scores
   - Expandable retrieval details

## 🔧 Installation & Setup

### Prerequisites
- Python 3.8+
- OpenAI API key

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd RAG-Based-Chatbot

# Install dependencies
pip install -r requirements.txt

# Set your OpenAI API key
export OPENAI_API_KEY='your-api-key-here'  # Linux/Mac
# or
set OPENAI_API_KEY=your-api-key-here  # Windows CMD
# or
$env:OPENAI_API_KEY='your-api-key-here'  # Windows PowerShell
```

### Run the Application

```bash
streamlit run ui/app.py
```

The app will open in your default browser at `http://localhost:8501`

## 📖 Usage

1. **Upload a Scientific Paper**: Click "Browse files" and upload a PDF of a research paper
2. **Wait for Processing**: The system will automatically:
   - Extract text from the PDF
   - Detect paper sections
   - Create semantic embeddings
   - Build the vector index
3. **View Detected Sections**: Check the sidebar to see all detected sections
4. **Configure Query Settings**:
   - Select specific sections to search (or "All Sections")
   - Adjust number of chunks to retrieve (3-10)
   - Toggle source attribution display
5. **Ask Questions**: Enter natural language questions about the paper
6. **Review Answers**: Get detailed answers with section citations and relevance scores
7. **Inspect Retrieval**: Expand "Retrieved Chunks Details" to see exactly what context was used

## 🎯 Example Questions

- What is the main contribution of this paper?
- What methodology was used in this research?
- What were the key results and findings?
- What datasets were used for evaluation?
- What are the limitations mentioned by the authors?
- What future work is suggested?

## Evaluation

The benchmark in `eval/` scores 48 questions against 50 section passages from 10 papers. It reports Precision@K, Recall@K, and MRR, plus faithfulness, citation checks, and a rubric for an LLM judge. The comparison is the original TF-IDF pipeline, semantic rank reweighting, hybrid dense-plus-BM25 retrieval, a cross-encoder that reranks the top 30 rank-reweighted candidates, and hierarchical retrieval that matches a sentence but answers from the surrounding subsection.

```bash
python -m eval.test_metrics
python -m eval.run_eval
```

Results are written to `EVALUATION_REPORT.md`. Add `--llm-judge` or `--llm-answers` when `OPENAI_API_KEY` is set.

## 🧪 Technical Details

### Section Detection
Automatically recognizes common scientific paper sections:
- Abstract, Introduction, Background
- Related Work, Literature Review
- Methodology, Methods, Materials and Methods
- Experimental Setup, Results, Findings
- Discussion, Conclusion
- References, Bibliography, Acknowledgments, Appendix

### Hybrid retrieval
Dense search embeds the query and the chunks with all-MiniLM-L6-v2, then promotes nearby sections of the top hit's paper. BM25 scores the same chunks, keeping tokens such as `GPT-3` and `28.4` intact and also indexing the pieces of a hyphenated form. Reciprocal rank fusion adds `1 / (60 + rank)` from each list.

### Rank-Based Re-weighting
After fusion, chunk weights are `exp(-0.3 * (rank - 1))` multiplied by the fused score and normalized. Flat scores fall back to rank decay alone.

### Embedding Model
- **Model**: all-MiniLM-L6-v2 (sentence-transformers)
- **Dimension**: 384
- **Similarity**: Cosine similarity via FAISS IndexFlatIP
- **Performance**: Fast inference, high quality semantic representations

## 📦 Dependencies

- **streamlit**: Web interface framework
- **faiss-cpu**: Efficient similarity search
- **PyPDF2**: PDF text extraction
- **langchain**: Text splitting utilities
- **sentence-transformers**: Semantic embeddings
- **openai**: GPT-4 API access
- **scikit-learn**: Additional ML utilities
- **numpy**: Numerical operations

## 🚀 Future Enhancements

- [ ] Support for multiple document comparison
- [ ] Citation extraction and linking
- [ ] Figure and table extraction
- [ ] Export conversation history
- [ ] Custom section definitions
- [ ] Multi-modal support (images, equations)

## 📄 License

MIT License

## 👥 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. 
