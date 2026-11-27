# The Price Is Right — Intelligent Product Pricing and Deal Discovery

## Description

The Price Is Right is an end-to-end product price prediction and intelligent deal discovery system that combines traditional machine learning, deep learning, large language models (LLMs), retrieval-augmented generation (RAG), and multi-agent orchestration.

The project uses Amazon product data to understand the relationship between product descriptions, features, categories, and prices. Multiple prediction approaches are developed and evaluated, ranging from traditional regression models to specialized fine-tuned language models.

The system extends product price prediction into a practical deal discovery application that scans online deals, estimates product values, identifies potential savings, and sends notifications about promising opportunities through an interactive dashboard.

## Objective

- Build a product price prediction system using textual product information.
- Prepare and preprocess large-scale product datasets for machine learning and LLM training.
- Compare traditional machine learning, deep learning, and frontier language models.
- Fine-tune an open-source Llama model using parameter-efficient fine-tuning.
- Evaluate base and fine-tuned language models on product pricing tasks.
- Improve price estimation using retrieval-augmented generation.
- Implement cloud-based inference for specialized pricing models.
- Combine multiple prediction approaches using an ensemble model.
- Develop a multi-agent system for discovering and evaluating online deals.
- Build an interactive dashboard for monitoring deals, predictions, and agent activities.

## Steps Followed

### 1. Data Collection and Curation

- Collected product metadata from the Amazon Reviews 2023 dataset using Hugging Face.
- Extracted relevant product information, including titles, descriptions, categories, features, and prices.
- Filtered incomplete and unsuitable product records.
- Implemented SQLite-based deduplication to remove duplicate products.
- Analyzed product price distributions, categories, and description lengths.
- Applied weighted sampling to improve the representation of different price ranges.
- Prepared training, validation, and testing datasets.

### 2. Data Preprocessing

- Developed a preprocessing pipeline to transform raw product information into structured product descriptions.
- Used large language models to extract relevant product characteristics and remove unnecessary information.
- Implemented batch processing using Groq to process large volumes of product data.
- Used checkpoint management to preserve processing progress and reduce repeated computation.
- Prepared structured product descriptions and pricing prompts for model training and evaluation.

### 3. Baseline and Traditional Machine Learning Models

Developed multiple baseline and traditional machine learning models to establish a performance benchmark for product price prediction.

The evaluated approaches include:

- Constant Price Prediction
- Linear Regression
- NLP-based Linear Regression
- Random Forest
- XGBoost

Product descriptions were converted into numerical features, allowing machine learning models to learn relationships between textual product information and prices.

Model performance was evaluated using Mean Absolute Error (MAE), Mean Squared Error (MSE), and R-squared (R²).

### 4. Deep Learning and Frontier LLMs

- Developed neural network models for predicting product prices from textual features.
- Implemented a deep neural network using PyTorch.
- Used residual connections, layer normalization, dropout, and nonlinear activation functions.
- Applied text vectorization and price normalization to support model training.
- Evaluated frontier language models, including GPT, Claude, Gemini, and Grok.
- Compared model predictions with traditional machine learning approaches and human price estimates.

### 5. Frontier Model Fine-Tuning

- Prepared structured training examples in JSONL format.
- Converted product descriptions and prices into suitable prompt-response pairs.
- Implemented an OpenAI model fine-tuning workflow.
- Evaluated fine-tuned model predictions against existing benchmarks.

This stage explores whether task-specific training improves the ability of frontier language models to estimate product prices.

### 6. Base Open-Source Model Evaluation

Evaluated the Llama 3.2 3B base model before specialized fine-tuning.

- Loaded product pricing datasets from Hugging Face.
- Prepared prompts containing product titles, categories, brands, descriptions, and features.
- Loaded the Llama tokenizer and causal language model.
- Applied 4-bit NF4 quantization to reduce GPU memory requirements.
- Generated price predictions from product descriptions.
- Extracted numerical price estimates from generated model responses.
- Compared predictions with actual product prices.

The quantized base model had a recorded memory footprint of approximately 2.2 GB.

This stage provides a reference for evaluating the potential benefits of specialized fine-tuning.

### 7. Specialized LLM Fine-Tuning Using QLoRA

Fine-tuned Llama 3.2 3B for product price prediction using Quantized Low-Rank Adaptation (QLoRA).

QLoRA combines low-bit model quantization with trainable adapter layers, allowing a large language model to be fine-tuned without updating all its original parameters. This reduces memory requirements and makes fine-tuning more accessible in GPU-constrained environments.

The training workflow includes:

- Loading the product pricing dataset from Hugging Face.
- Preparing tokenized product pricing prompts.
- Loading the base model using 4-bit NF4 quantization.
- Configuring LoRA adapters for attention projection layers.
- Implementing supervised fine-tuning using SFTTrainer.
- Monitoring training and validation performance using Weights & Biases.
- Saving model checkpoints at regular intervals.
- Publishing the trained model adapters to Hugging Face.

#### Training Configuration

| Parameter | Configuration |
|---|---|
| Base Model | Llama 3.2 3B |
| Fine-Tuning Technique | QLoRA |
| Quantization | 4-bit NF4 |
| Training Dataset | ed-donner/items_prompts_lite |
| Training Samples | 20,000 |
| Validation Samples | 500 |
| Epochs | 1 |
| Batch Size | 32 |
| Maximum Sequence Length | 128 |
| LoRA Rank | 32 |
| LoRA Alpha | 64 |
| LoRA Dropout | 0.1 |
| Learning Rate | 0.0001 |
| Optimizer | Paged AdamW 32-bit |
| Learning Rate Scheduler | Cosine |
| Checkpoint Interval | 100 steps |
| Experiment Tracking | Weights & Biases |

#### Training Results

The lite model successfully completed all 625 training steps in approximately 1 hour and 14 minutes.

| Training Step | Training Loss | Validation Loss |
|---|---:|---:|
| 100 | 1.3034 | 1.2910 |
| 200 | 1.2662 | 1.2706 |
| 300 | 1.2788 | 1.2755 |
| 400 | 1.2494 | 1.2566 |
| 500 | 1.2381 | 1.2547 |
| 600 | 1.2668 | 1.2488 |

The model achieved a recorded mean token accuracy of approximately 76.25% at step 600.

The overall reduction in validation loss indicates improvement in token prediction performance during training. Mean token accuracy should not be interpreted as product price prediction accuracy.

#### Hugging Face Model

The completed training notebook records the publication of the following model:

`yeshdamania/price-2026-10-29_20.12.22-lite`

The trained model was published to a private Hugging Face repository.

### 8. Fine-Tuned Model Testing and Evaluation

Implemented a reusable testing pipeline for evaluating fine-tuned language models on product price prediction.

- Loaded the quantized Llama base model.
- Loaded fine-tuned adapter weights using PEFT.
- Generated price predictions from product descriptions.
- Extracted numerical predictions from generated text.
- Compared estimated prices with actual product prices.
- Calculated Mean Absolute Error, Mean Squared Error, and R-squared.
- Created interactive actual-versus-predicted price scatter plots.
- Visualized cumulative prediction error with estimated 95% confidence intervals.

The testing notebook evaluates an existing full fine-tuned reference model from ed-donner on Hugging Face.

The recorded evaluation produced an average absolute prediction error of $39.40, with a reported confidence interval of ±$7.65.

This reference model evaluation is separate from the independently completed lite model training.

### 9. Model Performance Comparison

The following benchmark values are recorded in the model comparison notebook.

| Model | Average Absolute Prediction Error |
|---|---:|
| Constant Prediction | $106.18 |
| Linear Regression | $101.56 |
| NLP + Linear Regression | $76.81 |
| Random Forest | $72.28 |
| XGBoost | $68.23 |
| Human Benchmark | $87.62 |
| Neural Network | $63.97 |
| GPT-4.1 Nano | $62.51 |
| Grok 4.1 Fast | $57.62 |
| Gemini 3 Pro | $50.54 |
| Claude 4.5 Sonnet | $47.10 |
| GPT-5.1 | $44.74 |
| GPT-4.1 Nano Fine-Tuned | $75.91 |
| Deep Neural Network | $46.49 |
| Base Llama 3.2 (4-bit) | $110.72 |
| Fine-Tuned Llama Lite | $65.40 |
| Fine-Tuned Llama Full | $39.85 |

Lower prediction error indicates better price estimation performance.

The recorded full fine-tuned Llama benchmark has approximately 64% lower prediction error than the recorded base Llama benchmark.

These values represent the benchmark comparison included in the project notebooks. They include reference model results and different dataset configurations, rather than a single controlled experiment. The reference model results are not attributed to the independently trained lite model.

### 10. Retrieval-Augmented Generation (RAG)

Implemented a retrieval-augmented price prediction approach to provide additional product context to the language model.

- Generated product embeddings using the all-MiniLM-L6-v2 SentenceTransformer model.
- Stored product descriptions, embeddings, and price metadata in ChromaDB.
- Retrieved the five most similar products for an incoming product description.
- Included related product descriptions and prices in the prediction prompt.
- Used retrieved product information to support more informed price estimation.

This approach allows the language model to estimate prices using information from similar products rather than relying only on its existing knowledge.

### 11. Cloud-Based Model Deployment

- Configured Modal for remote language model inference.
- Implemented temporary remote inference functions and persistent pricing services.
- Developed class-based inference services with model caching.
- Loaded quantized language models in remote GPU environments.
- Integrated remote model predictions into the deal discovery system.

This architecture allows the application to access specialized language models without requiring all inference operations to run on the local computer.

### 12. Ensemble Price Prediction

Developed an ensemble prediction system that combines three different pricing approaches.

| Prediction Model | Contribution |
|---|---:|
| Frontier LLM with RAG | 80% |
| Specialized Fine-Tuned LLM | 10% |
| Deep Neural Network | 10% |

The final estimated price is calculated using a weighted combination of the three model predictions.

**Final Estimated Price =**

- 0.80 × Frontier Model Prediction
- + 0.10 × Specialist Model Prediction
- + 0.10 × Neural Network Prediction

The ensemble combines contextual reasoning, specialized language model knowledge, and numerical prediction capabilities.

### 13. Multi-Agent Deal Discovery System

Developed a multi-agent architecture in which different agents perform specialized tasks within the deal discovery workflow.

#### Scanner Agent

- Retrieves product deals from online RSS feeds.
- Extracts product descriptions, prices, features, and URLs.
- Uses structured language model outputs to select promising deals.
- Filters previously discovered deals using stored memory.

#### Frontier Agent

- Retrieves similar products from the Chroma vector database.
- Uses retrieved product descriptions and prices as additional context.
- Generates product value estimates using a frontier language model.

#### Specialist Agent

- Connects to the remotely deployed pricing model through Modal.
- Generates price estimates using a specialized fine-tuned language model.

#### Neural Network Agent

- Loads trained neural network weights.
- Converts product descriptions into numerical features.
- Generates independent product price predictions.

#### Ensemble Agent

- Preprocesses incoming product descriptions.
- Collects predictions from the Frontier, Specialist, and Neural Network agents.
- Combines predictions using weighted averaging.

#### Planning Agent

- Coordinates the deal discovery workflow.
- Compares advertised prices with estimated product values.
- Calculates potential savings.
- Selects the most promising deal.
- Triggers notifications when estimated savings exceed $50.

#### Autonomous Planning Agent

- Implements an alternative language model-driven planning approach.
- Uses function calling to access deal scanning and price estimation tools.
- Dynamically coordinates available tools to discover and evaluate opportunities.

#### Messaging Agent

- Generates concise deal notifications.
- Includes product information, estimated savings, and deal URLs.
- Sends notifications through Pushover.

The main application uses the rule-based Planning Agent, while the Autonomous Planning Agent provides an alternative tool-driven orchestration approach.

### 14. Intelligent Deal Discovery Workflow

The complete deal discovery workflow operates as follows:

1. The Scanner Agent retrieves available product deals from online RSS feeds.
2. Previously discovered deals are filtered using local memory.
3. Product descriptions are processed and passed to the Ensemble Agent.
4. The Frontier, Specialist, and Neural Network agents generate independent price estimates.
5. The Ensemble Agent combines the three predictions into a final estimated price.
6. The Planning Agent compares the estimated price with the advertised price.
7. Potential savings are calculated.
8. The most promising opportunity is selected.
9. Qualifying opportunities are sent through Pushover notifications.
10. Discovered opportunities are displayed in the Gradio dashboard.

### 15. Interactive Deal Discovery Dashboard

Developed an interactive application using Gradio to display discovered deals and monitor agent activities.

The dashboard includes:

- Product descriptions and advertised prices.
- Estimated product values.
- Potential savings.
- Product deal URLs.
- Agent execution logs.
- Product embedding visualization.
- Previously discovered opportunities.
- Periodic deal scanning.

The application maintains a local deal history to reduce repeated notifications about previously discovered opportunities.

### 16. System Architecture

```mermaid
flowchart TD
    A[Amazon Product Dataset] --> B[Data Collection and Preprocessing]
    B --> C[Model Training and Evaluation]

    C --> D[Frontier LLM with RAG]
    C --> E[Specialized Fine-Tuned LLM]
    C --> F[Deep Neural Network]

    B --> G[Product Embeddings]
    G --> H[ChromaDB]
    H --> D

    E --> I[Modal Remote Inference]

    D --> J[Ensemble Agent]
    I --> J
    F --> J

    K[Online RSS Deals] --> L[Scanner Agent]
    L --> M[Planning Agent]
    M --> J
    J --> N[Estimated Product Value]

    N --> O[Potential Savings Calculation]
    O --> P[Opportunity Selection]

    P --> Q[Gradio Dashboard]
    P --> R[Messaging Agent]
    R --> S[Pushover Notifications]
    P --> T[Local Deal Memory]
    T --> L
```

### 17. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy, Hugging Face Datasets, SQLite |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Large Language Models | OpenAI, Claude, Gemini, Grok, Llama |
| LLM Integration | LiteLLM, Groq |
| Fine-Tuning | Transformers, PEFT, LoRA, QLoRA, TRL |
| Quantization | BitsAndBytes |
| Embeddings | SentenceTransformers |
| Vector Database | ChromaDB |
| Cloud Deployment | Modal |
| Experiment Tracking | Weights & Biases |
| Web Scraping | BeautifulSoup, Feedparser, Requests |
| Data Visualization | Matplotlib, Plotly |
| Application Interface | Gradio |
| Notifications | Pushover |
| Development Environment | Jupyter Notebook, Google Colab |
| Version Control | Git, GitHub |

### 18. Repository Structure

```text
The_Price_Is_Right/
│
├── price_prediction/
│   ├── day1.ipynb
│   ├── day2.ipynb
│   ├── day3.ipynb
│   ├── day4.ipynb
│   ├── day5.ipynb
│   ├── human_in.csv
│   └── pricer/
│       ├── batch.py
│       ├── deep_neural_network.py
│       ├── evaluator.py
│       ├── items.py
│       ├── loaders.py
│       ├── parser.py
│       └── preprocessor.py
│
├── model_fine_tuning/
│   ├── day1.ipynb
│   ├── Day_2_base_model_evaluation.ipynb
│   ├── Day_3_Training.ipynb
│   ├── Day_5_Testing_our_Fine_tuned_model.ipynb
│   ├── results.ipynb
│   ├── util.py
│   └── pricer/
│       ├── evaluator.py
│       └── items.py
│
├── deal_finder/
│   ├── day1.ipynb
│   ├── day2.ipynb
│   ├── day3.ipynb
│   ├── day4.ipynb
│   ├── day5.ipynb
│   ├── results.ipynb
│   ├── deal_agent_framework.py
│   ├── hello.py
│   ├── llama.py
│   ├── log_utils.py
│   ├── price_is_right.py
│   ├── pricer_ephemeral.py
│   ├── pricer_service.py
│   ├── pricer_service2.py
│   └── agents/
│       ├── agent.py
│       ├── autonomous_planning_agent.py
│       ├── deals.py
│       ├── deep_neural_network.py
│       ├── ensemble_agent.py
│       ├── evaluator.py
│       ├── frontier_agent.py
│       ├── items.py
│       ├── messaging_agent.py
│       ├── neural_network_agent.py
│       ├── planning_agent.py
│       ├── preprocessor.py
│       ├── scanner_agent.py
│       └── specialist_agent.py
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

### 19. Running the Project

#### Clone the Repository

```bash
git clone https://github.com/damaniayesh/The_Price_Is_Right.git
cd The_Price_Is_Right
```

#### Install Dependencies

```bash
pip install -r requirements.txt
```

The fine-tuning and quantized model inference notebooks require a compatible GPU environment. Google Colab can be used for these notebooks.

#### Configure API Credentials

Configure the required credentials privately as environment variables or through Google Colab Secrets, depending on the implementation being executed.

The project uses credentials for services such as:

- OpenAI
- Anthropic
- Google Gemini
- xAI
- Groq
- Hugging Face
- Weights & Biases
- Modal
- Pushover

Not every service is required for every component.

#### Prepare the Application Resources

Before running the final application:

1. Prepare the product vector database using the vector database notebook in `deal_finder/`.
2. Obtain compatible trained neural network weights.
3. Configure the Modal pricing service.
4. Configure the required LLM credentials.
5. Configure the local Ollama preprocessing model or select a compatible alternative.
6. Configure Pushover credentials for notifications.

#### Launch the Application

```bash
cd deal_finder
python price_is_right.py
```

Run notebooks from their respective directories to preserve relative imports and file paths.

### 20. Limitations and Reproducibility

- The generated Chroma vector database and trained neural network weights are excluded from the repository because of their size.
- The independently trained lite model is stored in a private Hugging Face repository.
- Some model evaluations use existing reference models and benchmark results.
- The model comparison includes different dataset configurations and should not be interpreted as a single controlled experiment.
- The final application requires external services, compatible model resources, and API credentials.
- GPU-specific package compatibility may require additional environment configuration.
- The first notebook in the model fine-tuning directory contains a Colab reference.
- Estimated product values and potential savings are model predictions and do not guarantee actual market value.

### Intelligent Deal Discovery Dashboard

The final Gradio application provides an interactive interface for monitoring discovered deals, estimated product values, potential savings, and multi-agent execution.

![The Price Is Right - Final Application](Final_Output.jpeg)

## Conclusion

The Price Is Right demonstrates how traditional machine learning, deep learning, large language models, retrieval-augmented generation, and multi-agent systems can be combined to solve a practical product pricing problem.

The project progresses from large-scale data collection and preprocessing to model development, specialized language model fine-tuning, cloud-based inference, ensemble prediction, and intelligent deal discovery.

The successful completion of Llama 3.2 3B fine-tuning demonstrates the practical implementation of parameter-efficient language model training using QLoRA.

By combining multiple prediction approaches with agent-based orchestration, the system provides a practical approach to estimating product values, discovering potential savings, and presenting opportunities through an interactive application.

## Files for GitHub

### Price Prediction

- `price_prediction/day1.ipynb` — Data collection, curation, and exploratory analysis.
- `price_prediction/day2.ipynb` — Product description preprocessing and batch processing.
- `price_prediction/day3.ipynb` — Baseline and traditional machine learning models.
- `price_prediction/day4.ipynb` — Deep learning and frontier LLM evaluation.
- `price_prediction/day5.ipynb` — Frontier model fine-tuning.
- `price_prediction/human_in.csv` — Human price estimation input data.
- `price_prediction/pricer/` — Supporting data processing, training, and evaluation modules.

### Specialized Model Fine-Tuning

- `model_fine_tuning/day1.ipynb` — Fine-tuning notebook reference.
- `model_fine_tuning/Day_2_base_model_evaluation.ipynb` — Quantized base Llama model evaluation.
- `model_fine_tuning/Day_3_Training.ipynb` — Completed QLoRA training implementation.
- `model_fine_tuning/Day_5_Testing_our_Fine_tuned_model.ipynb` — Fine-tuned reference model evaluation.
- `model_fine_tuning/results.ipynb` — Model performance comparison.
- `model_fine_tuning/util.py` — Reusable evaluation and visualization utilities.
- `model_fine_tuning/pricer/` — Supporting product and evaluation modules.

### Intelligent Deal Discovery

- `deal_finder/day1.ipynb` — Remote model deployment.
- `deal_finder/day2.ipynb` — Vector database, RAG, and ensemble prediction.
- `deal_finder/day3.ipynb` — Deal scanning and notifications.
- `deal_finder/day4.ipynb` — Function calling and autonomous planning.
- `deal_finder/day5.ipynb` — Interactive application.
- `deal_finder/results.ipynb` — Model comparison visualization.
- `deal_finder/price_is_right.py` — Main Gradio application.
- `deal_finder/deal_agent_framework.py` — Agent orchestration and memory management.
- `deal_finder/pricer_service.py` — Remote pricing service.
- `deal_finder/pricer_service2.py` — Class-based remote pricing service.
- `deal_finder/pricer_ephemeral.py` — Temporary remote inference.
- `deal_finder/hello.py` — Modal execution examples.
- `deal_finder/llama.py` — Remote Llama inference.
- `deal_finder/log_utils.py` — Application logging utilities.
- `deal_finder/agents/` — Multi-agent implementation.

### Repository Configuration

- `README.md` — Project documentation.
- `requirements.txt` — Python dependencies.
- `.gitignore` — Excluded generated and private files.
- `LICENSE` — Repository license.

## Acknowledgements

This project builds upon the LLM Engineering implementations, datasets, and reference models provided by Ed Donner.

Original repository:
https://github.com/ed-donner/llm_engineering

Product dataset:
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
