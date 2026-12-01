# IST 495 AI Stock Market Analysis

This repository contains the code developed for my IST 495 internship project. It is a Windows-based stock-news collection, market analytics, sentiment-analysis, and reinforcement-learning paper-trading system.

The system collects financial news and social-market data, analyzes news sentiment with FinBERT, stores data in MongoDB, retrieves market data from Finviz, and runs a custom PyTorch reinforcement-learning agent that makes simulated BUY / WAIT / SELL decisions.

> This project is for educational/research use and paper trading only. It does not place real brokerage orders.

## System Requirements

This project is designed to run on **Windows only**.

Recommended setup:

- Windows 10 or Windows 11
- Python 3.10 or newer
- MongoDB Community Server
- Internet connection
- Git
- NVIDIA GPU with CUDA support is optional

The AI can run on CPU. If a compatible CUDA-enabled PyTorch installation is available, the program can use the GPU automatically.

## Main Features

- Collects financial news from RSS feeds
- Resolves company names and stock tickers
- Uses FinBERT for financial-news sentiment analysis
- Collects Stocktwits activity and sentiment
- Collects Finviz stock price, volume, market-cap, and daily-change data
- Saves analytics history to MongoDB
- Provides a Flask web interface
- Includes news, analytical, and AI-agent views
- Uses a custom PyTorch Dueling Double-DQN reinforcement-learning model
- Uses BUY, WAIT, and SELL actions
- Stores RL experiences and prediction history
- Tracks training steps, prediction accuracy, win rate, and portfolio performance
- Uses simulated slippage and trading costs
- Uses a paper-trading portfolio only

## Important Files

| File | Purpose |
| --- | --- |
| `app.py` | Starts the Flask website |
| `collector.py` | Runs one full collection and AI cycle |
| `scheduler.py` | Repeats collection every 3 minutes |
| `config.py` | Application configuration |
| `db.py` | MongoDB connection and collections |
| `init_db.py` | Initializes MongoDB and imports ticker data |
| `tickers.csv` | Company/ticker data used by the resolver |
| `ticker_resolver.py` | Resolves company names and ticker symbols |
| `news_sentiment.py` | FinBERT sentiment analysis |
| `finviz_client.py` | Finviz market-data collection |
| `stocktwits_scraper.py` | Stocktwits collection |
| `analytics_history.py` | Stores historical analytics |
| `trading_agent.py` | Main paper-trading agent |
| `trading_costs.py` | Simulated trading costs and slippage |
| `rl_state.py` | Builds neural-network features |
| `rl_brain.py` | PyTorch Dueling Double-DQN model |
| `rl_reward.py` | Reward and punishment logic |
| `rl_prediction.py` | Future-movement prediction tracking |
| `rl_config.py` | RL and trading settings |
| `bootstrap_rl_agent.py` | RL bootstrap utility |
| `models/rl_trading_agent.pt` | Saved model checkpoint |
| `templates/` | Flask HTML templates |

# Installation

## 1. Clone the Repository

Open PowerShell:

```powershell
git clone https://github.com/blakawps/IST-495-AI-stock-market-analasys.git
cd IST-495-AI-stock-market-analasys
```

## 2. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

## 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Start MongoDB

Install and start MongoDB Community Server.

The default connection is:

```text
mongodb://localhost:27017
```

The default database is:

```text
stock_news
```

The values can also be changed using environment variables.

## 5. Optional `.env` File

The project supports a local `.env` file.

Example:

```env
MONGO_URI=mongodb://localhost:27017
MONGO_DB_NAME=stock_news
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=true
RSS_USER_AGENT=StockNewsCollector/0.1
```

## 6. Initialize the Database

Run:

```powershell
python init_db.py
```

This creates required MongoDB indexes, inserts the default feeds and keywords, and imports supported U.S. stock records from `tickers.csv`.

## 7. Run One Collection Cycle

```powershell
python collector.py
```

The first run can take longer because Hugging Face may need to download the FinBERT model.

A normal collection cycle can:

1. Read financial RSS feeds
2. Detect companies and stock tickers
3. Analyze news using FinBERT
4. Update Finviz market data
5. Collect Stocktwits activity
6. Save analytics snapshots
7. Run the paper-trading RL agent

## 8. Start the Website

```powershell
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Automatic Collection

The system can run a collection cycle every 3 minutes.

You can use the scheduler controls in the Flask website, or run the scheduler directly:

```powershell
.\.venv\Scripts\activate
python scheduler.py
```

Use `Ctrl+C` to stop it when running directly.

# AI Agent

The AI Agent page is available at:

```text
http://127.0.0.1:5000/agent
```

The page displays:

- Agent status
- Neural-model status
- RL experience count
- Exploration epsilon
- Training steps
- Forecast records
- Prediction loss
- Paper cash
- Open positions
- Portfolio value
- Daily profit/loss
- Completed trades
- Win rate
- Prediction accuracy
- Individual AI observations and decisions

The custom neural network chooses between:

```text
BUY
WAIT
SELL
```

Future market data is not exposed to the model before it makes a decision. Later price data is used to evaluate previous actions and train the reinforcement-learning model.

# Reinforcement-Learning Components

The main RL files are:

- `rl_brain.py` — neural-network architecture and DDQN training
- `rl_state.py` — input features/state construction
- `rl_reward.py` — reward and punishment calculations
- `rl_prediction.py` — prediction tracking and evaluation
- `rl_config.py` — hyperparameters and trading rules
- `trading_agent.py` — agent execution and paper portfolio
- `trading_costs.py` — simulated execution costs

MongoDB stores the agent's long-term experiences and prediction history.

# Main MongoDB Collections

The application uses collections including:

- `headlines`
- `rss_feeds`
- `keywords`
- `companies`
- `market_data`
- `stocktwits_posts`
- `analytics_snapshots`
- `agent_state`
- `agent_positions`
- `agent_trades`
- `agent_decisions`
- `rl_market_history`
- `rl_pending_actions`
- `rl_experiences`
- `rl_trade_reviews`
- `rl_predictions`
- `rl_model_state`
- `rl_locks`

# External Data and Models

The project uses:

- Financial RSS feeds
- SEC press releases
- GlobeNewswire
- Finviz
- Stocktwits
- Hugging Face FinBERT (`ProsusAI/finbert`)

An internet connection is required for live data collection.

# Quick Start

```powershell
git clone https://github.com/blakawps/IST-495-AI-stock-market-analasys.git
cd IST-495-AI-stock-market-analasys

python -m venv .venv
.\.venv\Scripts\activate

pip install -r requirements.txt

python init_db.py
python collector.py
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

For continuous collection:

```powershell
python scheduler.py
```

# Notes for Evaluation

This repository is intended to be cloned and run by another person on a separate Windows machine.

Project paths are created relative to the repository folder rather than relying on the original development computer's absolute path.

The application is intended for educational use, research, and simulated paper trading.
