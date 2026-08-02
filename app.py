import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import json
import time
import threading
import queue
from datetime import datetime
import torch
import yaml
from types import SimpleNamespace
import logging

# ──────────────────────────────────────────────────────────────────────────────
# Module-level training state — lives for the entire process lifetime,
# survives Streamlit script reruns and browser disconnects.
# ──────────────────────────────────────────────────────────────────────────────

_TRAINING_LOCK = threading.Lock()

_TRAINING_STATE: dict = {
    "status":         "idle",
    "episode":        0,
    "total_episodes": 0,
    "current_task":   "",
    "losses":         {},
    "reward":         0.0,
    "epsilon":        1.0,
    "success_rate":   0.0,
    "is_running":     False,
    "is_complete":    False,
    "error":          None,
    "losses_history": [],
    "rewards_history": [],
}

_TRAINING_THREAD = None  # threading.Thread | None
_training_queue: queue.Queue = queue.Queue()


def _update_state(**kwargs) -> None:
    """Thread-safe write to _TRAINING_STATE. Called from worker thread."""
    with _TRAINING_LOCK:
        _TRAINING_STATE.update(kwargs)


def _read_state() -> dict:
    """Thread-safe snapshot read. Returns a shallow copy for the UI."""
    with _TRAINING_LOCK:
        return dict(_TRAINING_STATE)


def _drain_queue() -> None:
    """Drain all pending updates from the queue into _TRAINING_STATE."""
    while True:
        try:
            update = _training_queue.get_nowait()
            with _TRAINING_LOCK:
                _TRAINING_STATE.update(update)
        except queue.Empty:
            break


# Suppress Tornado WebSocketClosedError noise that occurs when the browser
# disconnects while the server still has pending writes queued up.
class _WebSocketClosedFilter(logging.Filter):
    _KEYWORDS = ("WebSocketClosedError", "StreamClosedError")

    def filter(self, record):
        # Check the main log message
        if any(kw in record.getMessage() for kw in self._KEYWORDS):
            return False
        # Check the formatted exception traceback (where the error actually appears)
        if record.exc_info:
            import traceback as _tb
            exc_text = "".join(_tb.format_exception(*record.exc_info))
            if any(kw in exc_text for kw in self._KEYWORDS):
                return False
        if record.exc_text and any(kw in record.exc_text for kw in self._KEYWORDS):
            return False
        return True

for _logger_name in ("tornado.application", "tornado.general", "asyncio"):
    logging.getLogger(_logger_name).addFilter(_WebSocketClosedFilter())

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from train import train_fa_agent, SmartDialogueTask
from evaluate import evaluate_agent
from agents.fa_agent import FAAgent
from utils.state_encoder import StateEncoder

# --- Page Configuration ---
st.set_page_config(
    page_title="FA-Agent Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Professional Look ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
        border: none;
    }
    .stButton>button:hover {
        background-color: #0056b3;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .header-style {
        color: #1e3a8a;
        font-weight: 700;
    }
    .sidebar .sidebar-content {
        background-color: #ffffff;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Sidebar Navigation ---
st.sidebar.title("🤖 FA-Agent")
st.sidebar.markdown("---")
page = st.sidebar.selectbox("Navigate", ["🏠 Home", "🚀 Training", "📊 Evaluation", "🔍 Analysis", "🎮 Playground"])
st.sidebar.markdown("---")

# --- Helper Functions ---
def load_all_configs():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_dir, "config", "config.yaml")
    if os.path.exists(config_path):
        return load_config(config_path)
    return None

def get_checkpoints():
    save_dir = "outputs"
    if not os.path.exists(save_dir):
        return []
    
    # Priority: Only show final models as requested
    final_models = [os.path.join(save_dir, f) for f in os.listdir(save_dir) if f.endswith("_final_model.pt")]
    
    if final_models:
        return final_models
    
    # Fallback if no final model exists yet (so user can still test)
    return [os.path.join(save_dir, f) for f in os.listdir(save_dir) if f.endswith(".pt")]

def get_results():
    save_dir = "outputs"
    if not os.path.exists(save_dir):
        return []
    return [os.path.join(save_dir, f) for f in os.listdir(save_dir) if f.endswith(".json")]


def _training_callback(status: str, data: dict | None = None) -> None:
    """
    Thread-safe callback passed to train_fa_agent().
    Runs on the WORKER thread — must NEVER touch Streamlit APIs directly.
    """
    if data is None:
        data = {}
    update: dict = {"status": status}

    if "episode" in data:
        update["episode"] = data["episode"]
    if "task_id" in data:
        update["current_task"] = str(data["task_id"])
    if "losses" in data:
        losses = data["losses"]
        update["losses"] = losses
        total = losses.get("total_loss")
        if total is not None:
            with _TRAINING_LOCK:
                _TRAINING_STATE["losses_history"].append(float(total))
    if "reward" in data:
        update["reward"] = float(data["reward"])
        with _TRAINING_LOCK:
            _TRAINING_STATE["rewards_history"].append(float(data["reward"]))
    if "epsilon" in data:
        update["epsilon"] = float(data["epsilon"])
    if "success_rate" in data:
        update["success_rate"] = float(data["success_rate"])

    _training_queue.put(update)


def _training_worker(args) -> None:
    """Background thread target — wraps train_fa_agent()."""
    try:
        _update_state(is_running=True, is_complete=False, error=None,
                      status="Training started...",
                      losses_history=[], rewards_history=[])
        train_fa_agent(args, status_callback=_training_callback)
        _update_state(is_running=False, is_complete=True, status="Training complete!")
    except Exception as exc:
        _update_state(is_running=False, is_complete=False,
                      error=str(exc), status=f"Error: {exc}")


@st.cache_data
def load_result_file(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

# ============================================================
# --- Action Map, Entity DB, and NLG for Playground ---
# ============================================================

# Domain action ranges — must match SmartDialogueTask.DOMAIN_ACTION_RANGES in train.py
DOMAIN_ACTION_RANGES = {
    'restaurant': (0,   65),
    'hotel':      (66,  131),
    'attraction': (132, 197),
    'train':      (198, 263),
    'taxi':       (264, 329),
    'hospital':   (330, 395),
}
PLAYGROUND_DOMAINS = ['restaurant', 'hotel', 'attraction', 'train', 'taxi', 'hospital']

# Ordered dialogue acts per domain (local index 0..N maps to these, rest cycle)
DOMAIN_ACTS = {
    'restaurant': [
        ('inform', 'name'), ('inform', 'food'), ('inform', 'area'), ('inform', 'pricerange'),
        ('inform', 'address'), ('inform', 'phone'), ('inform', 'postcode'),
        ('request', 'food'), ('request', 'area'), ('request', 'pricerange'),
        ('request', 'name'), ('request', 'day'), ('request', 'people'), ('request', 'time'),
        ('recommend', 'name'),
        ('book', 'day'), ('book', 'people'), ('book', 'time'),
        ('nobook', 'none'),
        ('offerbook', 'day'), ('offerbook', 'people'), ('offerbook', 'time'),
        ('offerbooked', 'reference'),
        ('nooffer', 'food'), ('nooffer', 'area'), ('nooffer', 'pricerange'),
        ('select', 'name'),
    ],
    'hotel': [
        ('inform', 'name'), ('inform', 'area'), ('inform', 'pricerange'), ('inform', 'type'),
        ('inform', 'parking'), ('inform', 'stars'), ('inform', 'internet'),
        ('inform', 'address'), ('inform', 'phone'), ('inform', 'postcode'),
        ('request', 'area'), ('request', 'pricerange'), ('request', 'type'),
        ('request', 'parking'), ('request', 'stars'), ('request', 'internet'),
        ('request', 'people'), ('request', 'day'), ('request', 'stay'),
        ('recommend', 'name'),
        ('book', 'people'), ('book', 'day'), ('book', 'stay'),
        ('nobook', 'none'),
        ('offerbook', 'people'), ('offerbook', 'day'), ('offerbook', 'stay'),
        ('offerbooked', 'reference'),
        ('nooffer', 'area'), ('nooffer', 'pricerange'), ('nooffer', 'type'),
        ('select', 'name'),
    ],
    'attraction': [
        ('inform', 'name'), ('inform', 'type'), ('inform', 'area'), ('inform', 'address'),
        ('inform', 'phone'), ('inform', 'postcode'), ('inform', 'price'), ('inform', 'open hours'),
        ('request', 'type'), ('request', 'area'), ('request', 'name'),
        ('recommend', 'name'),
        ('nooffer', 'type'), ('nooffer', 'area'),
        ('select', 'name'),
    ],
    'train': [
        ('inform', 'trainid'), ('inform', 'origin'), ('inform', 'destination'), ('inform', 'day'),
        ('inform', 'departure'), ('inform', 'arrival'), ('inform', 'duration'), ('inform', 'price'),
        ('request', 'origin'), ('request', 'destination'), ('request', 'day'),
        ('request', 'departure'), ('request', 'arrival'), ('request', 'people'),
        ('offerbook', 'trainid'), ('offerbook', 'people'),
        ('offerbooked', 'reference'),
        ('nobook', 'none'),
        ('nooffer', 'origin'), ('nooffer', 'destination'), ('nooffer', 'day'),
        ('select', 'trainid'),
    ],
    'taxi': [
        ('inform', 'car type'), ('inform', 'phone'),
        ('request', 'origin'), ('request', 'destination'), ('request', 'departure'), ('request', 'arrive'),
        ('book', 'car type'),
    ],
    'hospital': [
        ('inform', 'department'), ('inform', 'phone'), ('inform', 'address'), ('inform', 'postcode'),
        ('request', 'department'),
        ('nooffer', 'department'),
    ],
}

def build_action_map():
    """Build action ID → (domain, act_type, slot) aligned with SmartDialogueTask ranges."""
    action_map = {}
    for domain, (start, end) in DOMAIN_ACTION_RANGES.items():
        acts = DOMAIN_ACTS[domain]
        num_positions = end - start + 1  # 66
        for local_idx in range(num_positions):
            global_idx = start + local_idx
            # Cycle through the defined acts if there are fewer than 66
            act_type, act_slot = acts[local_idx % len(acts)]
            action_map[global_idx] = (domain, act_type, act_slot)
    for i in range(396, 400):
        action_map[i] = ('general', 'reqmore', 'none')
    return action_map

ACTION_MAP = build_action_map()

def encode_playground_state(belief_state, filled_slots, turn_count):
    """
    Encode dialogue state to match SmartDialogueTask._encode_state() format.

    State layout (393 dims):
      [0:6]    domain one-hot
      [6:72]   required action indicators  (slots user mentioned)
      [72:138] filled action indicators    (slots agent already informed)
      [138]    fraction of unfilled slots remaining
      [139]    normalised turn count
      [140:393] zeros
    """
    state = np.zeros(393)
    active_domain = list(belief_state.keys())[-1] if belief_state else None
    if not active_domain or active_domain not in PLAYGROUND_DOMAINS:
        return state

    domain_idx = PLAYGROUND_DOMAINS.index(active_domain)
    state[domain_idx] = 1.0  # domain one-hot [0:6]

    acts = DOMAIN_ACTS.get(active_domain, [])
    domain_constraints = belief_state.get(active_domain, {})
    domain_filled = filled_slots.get(active_domain, [])

    required_count = 0
    filled_count = 0
    for local_idx, (at, sl) in enumerate(acts):
        if local_idx >= 66:
            break
        if sl in domain_constraints:
            state[6 + local_idx] = 1.0   # required indicator
            required_count += 1
            if sl in domain_filled:
                state[72 + local_idx] = 1.0  # filled indicator
                filled_count += 1

    remaining = required_count - filled_count
    state[138] = remaining / max(required_count, 1)
    state[139] = min(turn_count / 20.0, 1.0)
    return state

def _load_entity_db():
    """Load real MultiWOZ database files and normalise field names."""
    import json as _json
    _db_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "db")

    def _load(name):
        path = os.path.join(_db_dir, f"{name}_db.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return _json.load(f)
        return []

    # --- Restaurant ---
    restaurants = []
    for r in _load("restaurant"):
        restaurants.append({
            "name":       r.get("name", ""),
            "food":       r.get("food", ""),
            "area":       r.get("area", ""),
            "pricerange": r.get("pricerange", ""),
            "address":    r.get("address", ""),
            "phone":      r.get("phone", ""),
            "postcode":   r.get("postcode", ""),
        })

    # --- Hotel ---
    hotels = []
    for h in _load("hotel"):
        hotels.append({
            "name":       h.get("name", ""),
            "area":       h.get("area", ""),
            "pricerange": h.get("pricerange", ""),
            "type":       h.get("type", ""),
            "stars":      str(h.get("stars", "")),
            "parking":    h.get("parking", ""),
            "internet":   h.get("internet", ""),
            "address":    h.get("address", ""),
            "phone":      h.get("phone", ""),
            "postcode":   h.get("postcode", ""),
        })

    # --- Attraction ---
    attractions = []
    for a in _load("attraction"):
        attractions.append({
            "name":       a.get("name", ""),
            "type":       a.get("type", ""),
            "area":       a.get("area", ""),
            "address":    a.get("address", ""),
            "phone":      a.get("phone", ""),
            "postcode":   a.get("postcode", ""),
            "price":      a.get("entrance fee", a.get("pricerange", "?")),
            "open hours": a.get("openhours", "?"),
        })

    # --- Train (leaveAt → departure, arriveBy → arrival, departure → origin) ---
    trains = []
    for t in _load("train"):
        trains.append({
            "trainid":     t.get("trainID", ""),
            "origin":      t.get("departure", ""),
            "destination": t.get("destination", ""),
            "day":         t.get("day", ""),
            "departure":   t.get("leaveAt", ""),
            "arrival":     t.get("arriveBy", ""),
            "duration":    t.get("duration", ""),
            "price":       t.get("price", ""),
        })

    # --- Taxi (single record → one entry per car type) ---
    taxis = []
    raw_taxi = _load("taxi")
    if raw_taxi:
        t = raw_taxi[0]
        raw_phone = t.get("taxi_phone", [""])[0] if t.get("taxi_phone") else ""
        # The DB stores a regex pattern; use a generic Cambridge taxi number instead
        phone = raw_phone if raw_phone and not raw_phone.startswith("^") else "01223 222111"
        for car in t.get("taxi_types", ["standard"]):
            taxis.append({"car type": car, "phone": phone})

    # --- Hospital ---
    hospitals = []
    for h in _load("hospital"):
        hospitals.append({
            "name":       "Addenbrooke's Hospital",
            "department": h.get("department", ""),
            "phone":      h.get("phone", ""),
            "address":    "Hills Road, Cambridge",
            "postcode":   "CB2 0QQ",
        })

    return {
        "restaurant": restaurants or [],
        "hotel":      hotels      or [],
        "attraction": attractions or [],
        "train":      trains      or [],
        "taxi":       taxis       or [],
        "hospital":   hospitals   or [],
    }

ENTITY_DB = _load_entity_db()

def lookup_entity(domain, belief_state):
    """Return the best-matching entity from ENTITY_DB for the given domain and belief state."""
    candidates = ENTITY_DB.get(domain, [])
    if not candidates:
        return None
    constraints = belief_state.get(domain, {})
    filtered = [e for e in candidates
                if all(e.get(k, '').lower() == v.lower()
                       for k, v in constraints.items() if k in e)]
    return filtered[0] if filtered else candidates[0]

def rule_based_action(belief_state, filled_slots, entity):
    """
    Temporary DB-driven action selection (no trained model needed).
    When training is complete, comment this out and restore agent.select_action().
    Returns (act_domain, act_type, act_slot).
    """
    if not belief_state:
        return ('general', 'reqmore', 'none')

    active_domain = list(belief_state.keys())[-1]

    if entity is None:
        return (active_domain, 'nooffer', 'none')

    domain_filled = filled_slots.get(active_domain, [])
    acts = DOMAIN_ACTS.get(active_domain, [])

    # Inform the next unfilled slot that has a real value in the matched entity
    for act_type, act_slot in acts:
        if act_type == 'inform' and act_slot not in domain_filled:
            if entity.get(act_slot):
                return (active_domain, 'inform', act_slot)

    # All key slots informed → offer booking
    return (active_domain, 'offerbook', 'none')

def get_response_text(act_domain, act_type, act_slot, entity, belief_state):
    """Convert a decoded dialogue act into a natural language response string."""
    d = act_domain

    if act_type == 'greet':
        return "Hello! How can I help you today?"
    if act_type == 'bye':
        return "Goodbye! Have a great day!"
    if act_type == 'reqmore':
        return "Is there anything else I can help you with?"
    if act_type == 'welcome':
        return "You're welcome! Is there anything else you need?"
    if act_type == 'sorry':
        return "I'm sorry about that. Could you please give me more details?"
    if act_type == 'repeat':
        return "Could you please repeat or clarify your request?"

    if act_type in ('nooffer', 'nobook'):
        c = belief_state.get(d, {})
        price = c.get('pricerange', '')
        area  = c.get('area', '')
        desc  = f"{price} {d} in the {area} area" if area else d
        if act_type == 'nooffer':
            return f"I'm sorry, I couldn't find any {desc.strip()} matching your request. Try broadening your search."
        return "I'm sorry, I was unable to complete the booking. Please check the details and try again."

    if act_type == 'inform':
        if entity is None:
            return f"I'm looking up {d} information for you."
        if act_slot == 'none':
            name = entity.get('name', entity.get('trainid', entity.get('car type', 'an option')))
            return f"I found **{name}** for you. Would you like more details?"
        slot_map = {
            'name':       lambda e: f"I found **{e['name']}** for you.",
            'address':    lambda e: f"The address is **{e.get('address', 'N/A')}**, {e.get('postcode', '')}.",
            'phone':      lambda e: f"The phone number is **{e.get('phone', 'N/A')}**.",
            'pricerange': lambda e: f"The price range is **{e.get('pricerange', 'N/A')}**.",
            'price':      lambda e: f"The price is **{e.get('price', 'N/A')}**.",
            'food':       lambda e: f"They serve **{e.get('food', 'N/A')}** cuisine.",
            'area':       lambda e: f"It is located in the **{e.get('area', 'N/A')}** area.",
            'type':       lambda e: f"It is a **{e.get('type', 'N/A')}**.",
            'stars':      lambda e: f"The hotel has **{e.get('stars', 'N/A')}** stars.",
            'parking':    lambda e: f"Parking is **{'available' if e.get('parking') == 'yes' else 'not available'}**.",
            'internet':   lambda e: f"Internet is **{'available' if e.get('internet') == 'yes' else 'not available'}**.",
            'open hours': lambda e: f"Opening hours: **{e.get('open hours', 'N/A')}**.",
            'departure':  lambda e: f"The train departs at **{e.get('departure', 'N/A')}**.",
            'arrival':    lambda e: f"The train arrives at **{e.get('arrival', 'N/A')}**.",
            'duration':   lambda e: f"The journey takes **{e.get('duration', 'N/A')}**.",
            'trainid':    lambda e: f"Train ID: **{e.get('trainid', 'N/A')}**.",
            'department': lambda e: f"Department: **{e.get('department', 'N/A')}**.",
            'car type':   lambda e: f"Available car: **{e.get('car type', 'N/A')}**. Call: {e.get('phone', '')}.",
            'reference':  lambda e: f"Booking confirmed! Reference: **REF-{abs(hash(e.get('name', 'X'))) % 9000 + 1000}**.",
        }
        fn = slot_map.get(act_slot)
        if fn:
            return fn(entity)
        val = entity.get(act_slot, entity.get('name', 'N/A'))
        return f"The {act_slot} is **{val}**."

    if act_type == 'request':
        questions = {
            'food':        "What type of cuisine are you looking for?",
            'area':        f"Which area would you prefer the {d} to be in? (centre/north/south/east/west)",
            'pricerange':  "What is your preferred price range? (cheap/moderate/expensive)",
            'name':        f"Do you have a specific {d} name in mind?",
            'day':         "What day would you like? (e.g. monday, tuesday...)",
            'people':      "How many people will be in your party?",
            'time':        "What time would you like to book?",
            'stay':        "How many nights would you like to stay?",
            'origin':      "Where will you be travelling from?",
            'destination': "Where would you like to travel to?",
            'departure':   "What time would you like to depart?",
            'arrive':      "What time do you need to arrive by?",
            'type':        f"What type of {d} are you looking for?",
            'stars':       "How many stars would you like the hotel to have?",
            'parking':     "Do you need parking?",
            'internet':    "Do you require internet access?",
            'department':  "Which hospital department are you looking for?",
        }
        return questions.get(act_slot, f"Could you tell me the {act_slot} you're looking for?")

    if act_type == 'recommend':
        if entity:
            return f"I would recommend **{entity.get('name', 'this option')}**. Would you like more details or shall I make a booking?"
        return "Let me find you the best available option."

    if act_type == 'select':
        return "There are a few options available. Could you clarify which one you prefer?"

    if act_type == 'offerbook':
        if entity:
            return f"I can book **{entity.get('name', 'this')}** for you. Shall I go ahead?"
        return "Would you like me to make a booking?"

    if act_type == 'offerbooked':
        if entity:
            ref = f"REF-{abs(hash(entity.get('name', 'X'))) % 9000 + 1000}"
            return f"Your booking at **{entity.get('name', 'the venue')}** is confirmed! Reference: **{ref}**."
        return "Your booking has been confirmed!"

    if act_type in ('book', 'confirm'):
        if entity:
            return f"I've confirmed the booking at **{entity.get('name', 'the venue')}**. Is there anything else I can help with?"
        return "Booking confirmed! Is there anything else I can help with?"

    return "I'm processing your request. Could you provide more details?"

# ============================================================

if page == "🏠 Home":
    st.title("Welcome to FA-Agent Dashboard")
    st.markdown("""
    ### Continual Dialogue Policy Learning with Forgetting Preventor and Adaptation Accelerator
    
    FA-Agent is a state-of-the-art framework for training dialogue agents that can learn new tasks sequentially without forgetting previous ones.
    
    #### Key Components:
    - **DQN Policy**: The core RL engine.
    - **Forgetting Preventor (FP)**: Mitigates catastrophic forgetting by preserving knowledge from previous tasks.
    - **Adaptation Accelerator (AA)**: Speeds up adaptation to new tasks using IRM-based techniques.
    - **Replay Manager**: Efficiently manages experiences across different domains.
    
    Use the sidebar to navigate through the different stages of the agent lifecycle:
    - **Training**: Launch new experiments and monitor progress.
    - **Evaluation**: Test your trained models on various domains.
    - **Analysis**: Deep dive into the performance and transfer metrics.
    """)
    
    # Quick Stats Overview
    st.subheader("System Overview")
    col1, col2, col3 = st.columns(3)
    
    checkpoints = get_checkpoints()
    results = get_results()
    
    with col1:
        st.metric("Total Models", len(checkpoints))
    with col2:
        st.metric("Experiments Run", len(results))
    with col3:
        st.metric("Device", "CUDA" if torch.cuda.is_available() else "CPU")

elif page == "🚀 Training":
    st.title("Train New FA-Agent")
    
    config = load_all_configs()
    
    with st.expander("Hyperparameters", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            task_order = st.selectbox("Task Order", ["A", "B", "C"], index=0)
            episodes = st.number_input("Episodes per Task", min_value=100, max_value=100000, value=25000, step=100)
        with col2:
            lr = st.number_input("Learning Rate", min_value=0.0001, max_value=0.1, value=0.005, format="%.4f")
            batch_size = st.number_input("Batch Size", min_value=8, max_value=256, value=32)
            
    # ── Drain pending worker updates before rendering ───────────────────────
    _drain_queue()
    state = _read_state()

    # ── Set total_episodes from UI widget (avoids changing train.py) ────────
    if not state["is_running"] and not state["is_complete"]:
        with _TRAINING_LOCK:
            _TRAINING_STATE["total_episodes"] = episodes

    # ── Button ──────────────────────────────────────────────────────────────
    if state["is_running"]:
        st.info("Training is already running in the background. Monitor progress below.")
    else:
        if st.button("Start Training"):
            if _TRAINING_THREAD is not None and _TRAINING_THREAD.is_alive():
                st.warning("A training thread is already alive. Please wait for it to complete.")
            else:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                config_path = os.path.join(base_dir, "config", "config.yaml")
                args = SimpleNamespace(
                    config=config_path,
                    task_order=task_order,
                    episodes=episodes,
                    mode='train'
                )
                with _TRAINING_LOCK:
                    _TRAINING_STATE["losses_history"] = []
                    _TRAINING_STATE["rewards_history"] = []
                    _TRAINING_STATE["total_episodes"] = episodes

                _TRAINING_THREAD = threading.Thread(
                    target=_training_worker,
                    args=(args,),
                    daemon=True,
                    name="fa-agent-training"
                )
                _TRAINING_THREAD.start()
                st.rerun()

    # ── Status display and polling ───────────────────────────────────────────
    state = _read_state()
    if state["is_running"] or state["is_complete"] or state["error"]:
        st.subheader("Training Status")

        if state["error"]:
            st.error(f"Training failed: {state['error']}")
        elif state["is_complete"]:
            st.success("Training completed successfully!")
        else:
            st.info(state["status"])

        total = state["total_episodes"]
        current_ep = state["episode"]
        if total > 0:
            st.progress(min(1.0, current_ep / total),
                        text=f"Episode {current_ep} / {total}")

        if state["current_task"] != "":
            st.caption(f"Current task: {state['current_task']}")

        st.subheader("Live Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Epsilon",      f"{state['epsilon']:.4f}")
        m2.metric("Last Reward",  f"{state['reward']:.3f}")
        m3.metric("Success Rate", f"{state['success_rate']:.2f}")
        losses = state.get("losses", {})
        m4.metric("Total Loss",   f"{losses.get('total_loss', 0.0):.4f}" if losses else "—")

        chart_col1, chart_col2 = st.columns(2)
        with _TRAINING_LOCK:
            losses_snap  = list(_TRAINING_STATE["losses_history"])
            rewards_snap = list(_TRAINING_STATE["rewards_history"])
        if losses_snap:
            chart_col1.subheader("Loss")
            chart_col1.line_chart(losses_snap)
        if rewards_snap:
            chart_col2.subheader("Episode Reward")
            chart_col2.line_chart(rewards_snap)

        # Auto-poll every 2s while training is running
        if state["is_running"]:
            time.sleep(2)
            st.rerun()

elif page == "📊 Evaluation":
    st.title("Model Evaluation")
    
    checkpoints = get_checkpoints()
    if not checkpoints:
        st.warning("No checkpoints found in 'outputs/'. Please train a model first.")
    else:
        selected_checkpoint = st.selectbox("Select Checkpoint", checkpoints)
        task_order = st.selectbox("Evaluation Task Order", ["A", "B", "C"])
        eval_episodes = st.slider("Episodes per task", 10, 500, 100)
        
        if st.button("Run Evaluation"):
            st.info(f"Evaluating model: {os.path.basename(selected_checkpoint)}...")
            
            # Setup evaluation
            config = load_all_configs()
            state_encoder = StateEncoder()
            agent = FAAgent(config)
            agent.load_checkpoint(selected_checkpoint)
            agent.set_eval_mode()
            
            task_list = config.tasks.task_orders[task_order]
            tasks = [SmartDialogueTask(domain) for domain in task_list]
            
            results = evaluate_agent(agent, tasks, state_encoder, num_episodes=eval_episodes)
            
            # Display Results
            st.subheader("Evaluation Results")
            df = pd.DataFrame(results).T
            st.table(df)
            
            # Radar chart or Bar chart for success rates
            st.bar_chart(df['success_rate'])

elif page == "🔍 Analysis":
    st.title("Experiment Analysis")
    
    results_files = get_results()
    if not results_files:
        st.warning("No result files found in 'outputs/'.")
    else:
        selected_result = st.selectbox("Select Result File", results_files)
        
        try:
            data = load_result_file(selected_result)
            
            # Extract name from data or filename
            exp_name = data.get('experiment_name')
            if not exp_name:
                exp_name = os.path.basename(selected_result).replace('.json', '')
            
            st.subheader(f"Experiment: {exp_name}")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Configuration Summary:**")
                config_data = data.get('config')
                if config_data:
                    st.json(config_data, expanded=False)
                else:
                    st.info("Configuration data not available in this intermediate result file.")
            
            with col2:
                st.write("**Continual Learning Metrics:**")
                bwt = data.get('bwt_metrics', {})
                if bwt:
                    for k, v in bwt.items():
                        st.metric(k.replace('_', ' ').title(), f"{v:.4f}")
                else:
                    st.info("CL metrics are computed at the end of training (save _final.json).")
            
            st.divider()
            
            # Support for both "results_history" (list of dicts) and "training_losses"
            history = data.get('results_history', [])
            if history:
                st.subheader("Success Rate over Tasks")
                
                # Downsample if history is too large for performance
                if len(history) > 1000:
                    step = len(history) // 500
                    history = history[::step]
                    st.caption(f"Note: Data downsampled for performance (showing 1 every {step} points)")

                task_performance = {}
                for i, result in enumerate(history):
                    for task_name, metrics in result.items():
                        if task_name not in task_performance:
                            # Fill previous steps with NaN or 0 if task appeared late
                            task_performance[task_name] = [None] * i
                        task_performance[task_name].append(metrics.get('success_rate', 0))
                
                # Normalize lengths (fill with None)
                max_len = len(history)
                for task_name in task_performance:
                    if len(task_performance[task_name]) < max_len:
                        task_performance[task_name] += [None] * (max_len - len(task_performance[task_name]))
                
                perf_df = pd.DataFrame(task_performance)
                st.line_chart(perf_df)
            
            st.subheader("Training Loss Trajectory")
            losses = data.get('training_losses', {})
            if losses and 'total_loss' in losses:
                loss_list = losses['total_loss']
                if len(loss_list) > 2000:
                    step = len(loss_list) // 1000
                    loss_list = loss_list[::step]
                    st.caption(f"Note: Loss data downsampled for performance (showing 1 every {step} points)")
                st.line_chart(loss_list)
            else:
                st.info("No detailed training losses available in this file.")
                
        except Exception as e:
            st.error(f"Error loading result file: {e}")

elif page == "🎮 Playground":
    st.title("Interactive Chatbot")
    st.markdown("""
    Type a message to the agent! The bot will use its **trained policy** to decide the best action.
    *Example: "I want a cheap restaurant in the centre"*
    """)
    
    # ── TEMPORARY: checkpoint gate commented out until training is complete ──
    # checkpoints = get_checkpoints()
    # if not checkpoints:
    #     st.warning("No checkpoints found. Please train a model first.")
    # else:

    with st.sidebar:
        st.subheader("Playground Settings")
        # selected_checkpoint = st.selectbox("Select Model", get_checkpoints())  # restore after training
        if st.button("Reset Chat"):
            st.session_state.chat_history = []
            st.session_state.belief_state = {}
            st.session_state.turn_count = 0
            st.session_state.filled_slots = {}
            st.rerun()

    # ── TEMPORARY: model loading commented out until training is complete ────
    # @st.cache_resource
    # def get_agent_and_encoder(checkpoint_path):
    #     config = load_all_configs()
    #     encoder = StateEncoder()
    #     fa_agent = FAAgent(config)
    #     fa_agent.load_checkpoint(checkpoint_path)
    #     fa_agent.set_eval_mode()
    #     return fa_agent, encoder

    # Simple NLU Assistant
    class SimpleNLU:
        def __init__(self, ontology):
            self.ontology = ontology

        def parse(self, text, current_belief):
            text = text.lower()
            new_belief = current_belief.copy()

            # Simple keyword matching for domain and slots
            for domain, info in self.ontology.items():
                if domain in text:
                    if domain not in new_belief:
                        new_belief[domain] = {}

                    # Match slot values
                    for slot, values in info['values'].items():
                        for val in values:
                            if val.lower() in text:
                                new_belief[domain][slot] = val

            # If no domain matched but slots did, try to infer domain
            if not any(d in text for d in self.ontology.keys()):
                for domain, info in self.ontology.items():
                    for slot, values in info['values'].items():
                        for val in values:
                            if val.lower() in text:
                                if domain not in new_belief: new_belief[domain] = {}
                                new_belief[domain][slot] = val

            return new_belief

    try:
        # ── TEMPORARY: agent loading commented out until training is complete ──
        # agent, state_encoder = get_agent_and_encoder(selected_checkpoint)
        state_encoder = StateEncoder()  # used only for NLU ontology; no checkpoint needed
        nlu = SimpleNLU(state_encoder.ontology)

        # Initialize Session State
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        if "belief_state" not in st.session_state:
            st.session_state.belief_state = {}
        if "turn_count" not in st.session_state:
            st.session_state.turn_count = 0
        if "filled_slots" not in st.session_state:
            st.session_state.filled_slots = {}

        # Display Chat History
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        # User Input
        if prompt := st.chat_input("How can I help you?"):
            # 1. User Message
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)

            # 2. Process State (NLU) with synonym preprocessing
            _SYNONYMS = {
                'costiest': 'expensive', 'priciest': 'expensive', 'most expensive': 'expensive',
                'cheapest': 'cheap', 'inexpensive': 'cheap', 'affordable': 'cheap',
                'mid-range': 'moderate', 'midrange': 'moderate', 'middle': 'moderate',
                'guesthouse': 'guesthouse', 'b&b': 'guesthouse', 'bed and breakfast': 'guesthouse',
            }
            _nlu_text = prompt.lower()
            for _syn, _val in _SYNONYMS.items():
                _nlu_text = _nlu_text.replace(_syn, _val)
            st.session_state.belief_state = nlu.parse(_nlu_text, st.session_state.belief_state)
            st.session_state.turn_count += 1

            # ── TEMPORARY: RL policy commented out until training is complete ──
            # 3. Agent Decision (Policy)
            # state_vector = encode_playground_state(
            #     st.session_state.belief_state,
            #     st.session_state.filled_slots,
            #     st.session_state.turn_count
            # )
            # action_idx = agent.select_action(state_vector, epsilon=0)
            # act_domain, act_type, act_slot = ACTION_MAP.get(action_idx, ('general', 'reqmore', 'none'))
            # active_domain = list(st.session_state.belief_state.keys())[-1] if st.session_state.belief_state else "general"
            # lookup_domain = act_domain if act_domain in ENTITY_DB else active_domain
            # entity = lookup_entity(lookup_domain, st.session_state.belief_state)

            # 3. TEMPORARY: Rule-based DB lookup (replaces RL policy for now)
            active_domain = list(st.session_state.belief_state.keys())[-1] if st.session_state.belief_state else None
            entity = lookup_entity(active_domain, st.session_state.belief_state) if active_domain else None
            act_domain, act_type, act_slot = rule_based_action(
                st.session_state.belief_state,
                st.session_state.filled_slots,
                entity
            )

            # Track filled slots so the state signal updates each turn
            if act_type == 'inform' and act_slot not in ('none', 'reference'):
                if act_domain not in st.session_state.filled_slots:
                    st.session_state.filled_slots[act_domain] = []
                if act_slot not in st.session_state.filled_slots[act_domain]:
                    st.session_state.filled_slots[act_domain].append(act_slot)

            # Compute db_matches for the expander display
            db_matches = {
                d: len([e for e in ENTITY_DB.get(d, [])
                         if all(e.get(k, '').lower() == v.lower()
                                for k, v in st.session_state.belief_state.get(d, {}).items() if k in e)])
                   or len(ENTITY_DB.get(d, []))
                for d in st.session_state.belief_state.keys()
            }

            # 4. Generate natural language response using templates
            response_text = get_response_text(act_domain, act_type, act_slot, entity, st.session_state.belief_state)
            response = response_text + "\n\n"
            # response += f"**Action:** `{act_domain}-{act_type}-{act_slot}`  \n"
            # response += f"**Action:** `{act_domain}-{act_type}-{act_slot}` (ID: `{action_idx}`)  \n"  # restore after training

            st.session_state.chat_history.append({"role": "assistant", "content": response})
            with st.chat_message("assistant"):
                st.write(response)

                # ── TEMPORARY: RL internals expander commented out ──
                # with st.expander("🔍 Policy Analysis (RL Internals)"):
                #     st.json({
                #         "recognized_belief": st.session_state.belief_state,
                #         "db_matches": db_matches,
                #         "final_action_id": int(action_idx),
                #         "decoded_action": f"{act_domain}-{act_type}-{act_slot}",
                #         "matched_entity": entity,
                #         "turn_count": st.session_state.turn_count,
                #         "state_vector_magnitude": float(np.linalg.norm(state_vector))
                #     })
                #     st.line_chart(state_vector[:100])

                with st.expander("🔍 DB Lookup Details"):
                    st.json({
                        "recognized_belief": st.session_state.belief_state,
                        "db_matches": db_matches,
                        "decoded_action": f"{act_domain}-{act_type}-{act_slot}",
                        "matched_entity": entity,
                        "turn_count": st.session_state.turn_count,
                    })

            st.rerun()

    except Exception as e:
        st.error(f"Chatbot Error: {e}")
        st.button("Clear State & Retry", on_click=lambda: st.session_state.clear())
