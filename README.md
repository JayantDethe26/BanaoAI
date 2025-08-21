# 🏦 FinVerse AI - Your Personal Financial Intelligence Assistant

FinVerse AI is a domain-specific financial intelligence assistant that combines the power of Retrieval-Augmented Generation (RAG), real-time web search, and Google's Gemini 2.0 model to provide comprehensive financial guidance and insights.

## ✨ Features

### 🎯 **Domain-Specific Expertise**
- Specialized in personal finance, investments, budgeting, debt management, and retirement planning
- Filters out non-financial queries to maintain focus and accuracy

### 📚 **Intelligent Knowledge Sources**
- **PDF Knowledge Base**: Extract and index financial documents from your local library
- **Real-time Web Search**: Get current market data, rates, and financial news via SerpAPI
- **Built-in LLM Knowledge**: Leverages Gemini 2.0's extensive financial knowledge

### 💬 **Smart Conversation Features**
- **Persistent Chat History**: Maintains context across sessions
- **Intelligent Web Search Detection**: Automatically searches for real-time data when needed
- **Context-Aware Responses**: Combines multiple information sources for comprehensive answers

### 🔧 **Technical Capabilities**
- **RAG Implementation**: ChromaDB for efficient document retrieval
- **Automatic PDF Processing**: Extracts text from PDF documents using PyMuPDF
- **Embedding-based Search**: Google's embedding-001 model for semantic similarity
- **Robust Error Handling**: Graceful fallbacks and error management

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Google AI API key (for Gemini)
- SerpAPI key (optional, for web search)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/JayantDethe26/BanaoAI.git
   cd BanaoAI
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   SERPAPI_API_KEY=your_serpapi_key_here  # Optional
   HF_TOKEN=your_huggingface_token_here   # Optional
   ```

4. **Add your financial documents** (Optional)
   
   Create a `books/` folder and add your PDF financial documents:
   ```bash
   mkdir books
   # Add your financial PDFs to this folder
   ```

5. **Run the application**
   ```bash
   python practice.py
   ```

## 📋 Dependencies

```txt
fitz              # PyMuPDF for PDF processing
requests          # HTTP requests for web search
python-dotenv     # Environment variable management
langchain         # LLM framework
langchain-google-genai  # Google AI integration
langchain-chroma  # Vector database
google-generativeai     # Google Gemini API
chromadb          # Vector storage
```

## 🏗️ Architecture

```mermaid
graph TD
    A[User Query] --> B{Finance Related?}
    B -->|No| C[Domain Filter Response]
    B -->|Yes| D{Needs Real-time Data?}
    D -->|Yes| E[SerpAPI Web Search]
    D -->|No| F[Skip Web Search]
    E --> G[Combine Sources]
    F --> G
    G --> H{PDF Knowledge Available?}
    H -->|Yes| I[RAG Retrieval]
    H -->|No| J[LLM Knowledge Only]
    I --> K[Generate Response]
    J --> K
    K --> L[Save to History]
    L --> M[Return Response]
```

## 💡 Usage Examples

### Basic Financial Questions
```
You: What's the difference between a Roth IRA and traditional IRA?
AI: A Roth IRA and traditional IRA differ primarily in their tax treatment...
```

### Real-time Market Data
```
You: What's the current price of Bitcoin?
AI: 🔎 Searching the web for real-time information...
Based on current market data, Bitcoin is trading at...
```

### Document-based Queries
```
You: What does my investment guide say about portfolio diversification?
AI: 📚 Retrieving from knowledge base...
According to your financial documents, portfolio diversification...
```

## 🔧 Configuration

### Customizing Search Triggers

The system automatically triggers web search for queries containing:
- Time indicators: "today", "latest", "current", "now", "recent"
- Financial data: "price", "rate", "market", "stock", "news"
- Currencies: "dollar", "rupee", "euro", "bitcoin", "crypto"

Modify the `realtime_indicators` list in the `needs_web_search()` function to customize this behavior.

### Adjusting Retrieval Parameters

```python
# Modify chunk size for document processing
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Adjust chunk size
    chunk_overlap=200  # Adjust overlap
)

# Adjust number of retrieved documents
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})  # Change k value
```

## 📁 Project Structure

```
BanaoAI/
├── main.py              # Main application file
├── requirements.txt     # Python dependencies
├── .env                # Environment variables
├── .gitignore          # Git ignore file
├── README.md           # This file
├── books/              # PDF documents folder
├── chat_history.json   # Persistent chat history
├── datatext.txt        # Extracted PDF text
└── retriever_store_gemini/  # ChromaDB vector store
```

## 🛡️ Error Handling

The application includes robust error handling for:
- Missing API keys (graceful degradation)
- PDF processing errors
- Network connectivity issues
- Invalid user inputs
- Context overflow management

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Google AI](https://ai.google.dev/) for the Gemini 2.0 model
- [LangChain](https://langchain.com/) for the RAG framework
- [SerpAPI](https://serpapi.com/) for real-time web search
- [ChromaDB](https://www.trychroma.com/) for vector storage

## 📞 Support

For support, questions, or suggestions:
- Create an [issue](https://github.com/JayantDethe26/BanaoAI/issues)
- Email: [dethejayant@gmail.com]
- LinkedIn: [www.linkedin.com/in/jayant-dethe-728a0726a]

---

**Made with ❤️ for the financial community**

> ⚠️ **Disclaimer**: This AI assistant provides educational information only and should not be considered as professional financial advice. Always consult with qualified financial advisors for investment decisions.