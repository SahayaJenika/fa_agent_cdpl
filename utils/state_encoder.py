import numpy as np
import json
from typing import Dict, List, Any

class StateEncoder:
    """
    State encoder for dialogue system
    
    Encodes dialogue state into 393-dimensional vector including:
    - Belief state (slot-value pairs)
    - Database matching info  
    - User actions from current turn
    - Previous turn information
    """
    
    def __init__(self, ontology_path=None):
        """
        Initialize state encoder
        
        Args:
            ontology_path: Path to ontology JSON file
        """
        self.state_dim = 393
        
        # Default ontology for MultiWOZ (simplified)
        self.ontology = {
            'restaurant': {
                'slots': ['food', 'price range', 'area', 'name', 'address', 'phone', 'postcode', 'book day', 'book people', 'book time'],
                'values': {
                    'food': ['chinese', 'italian', 'indian', 'british', 'spanish', 'french', 'thai', 'vietnamese', 'turkish'],
                    'price range': ['cheap', 'moderate', 'expensive'],
                    'area': ['centre', 'north', 'south', 'east', 'west']
                }
            },
            'hotel': {
                'slots': ['name', 'area', 'price range', 'type', 'parking', 'book people', 'book day', 'book stay', 'stars', 'internet', 'address', 'phone', 'postcode'],
                'values': {
                    'type': ['hotel', 'guesthouse'],
                    'parking': ['yes', 'no'],
                    'internet': ['yes', 'no'],
                    'price range': ['cheap', 'moderate', 'expensive'],
                    'area': ['centre', 'north', 'south', 'east', 'west'],
                    'stars': ['1', '2', '3', '4', '5']
                }
            },
            'attraction': {
                'slots': ['name', 'area', 'type', 'address', 'phone', 'postcode', 'price', 'open hours'],
                'values': {
                    'type': ['museum', 'park', 'cinema', 'theatre', 'nightclub', 'architecture', 'church', 'college'],
                    'area': ['centre', 'north', 'south', 'east', 'west'],
                    'price': ['free', 'cheap', 'moderate', 'expensive']
                }
            },
            'train': {
                'slots': ['origin', 'destination', 'day', 'departure', 'arrival', 'duration', 'price', 'car', 'book people', 'leave at', 'arrive by'],
                'values': {
                    'day': ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'],
                    'car': ['yes', 'no']
                }
            },
            'taxi': {
                'slots': ['origin', 'destination', 'departure', 'arrive', 'car type', 'phone'],
                'values': {
                    'car type': ['standard', 'people carrier', 'luxury', 'taxi']
                }
            },
            'hospital': {
                'slots': ['department', 'phone', 'address', 'postcode', 'name'],
                'values': {
                    'department': ['accident and emergency', 'dermatology', 'ear nose and throat', 'gynaecology', 'maternity', 'neurology', 'pediatrics', 'radiology', 'urology']
                }
            }
        }
        
        if ontology_path:
            self.load_ontology(ontology_path)
        
        self._build_encoding_maps()
    
    def load_ontology(self, ontology_path):
        """Load ontology from JSON file"""
        with open(ontology_path, 'r') as f:
            self.ontology = json.load(f)
    
    def _build_encoding_maps(self):
        """Build encoding maps for efficient one-hot encoding"""
        self.slot_maps = {}
        self.value_maps = {}
        self.action_map = {}
        
        # Build slot-value encoding maps
        slot_offset = 0
        for domain, domain_info in self.ontology.items():
            self.slot_maps[domain] = {}
            self.value_maps[domain] = {}
            
            for slot in domain_info['slots']:
                slot_idx = slot_offset
                self.slot_maps[domain][slot] = slot_idx
                
                # Count possible values for this slot
                values = domain_info['values'].get(slot, [])
                num_values = len(values)
                
                self.value_maps[domain][slot] = {
                    'offset': slot_offset,
                    'count': num_values,
                    'value_to_idx': {v: i for i, v in enumerate(values)}
                }
                
                slot_offset += num_values
        
        # Reserve space for belief state, db info, user acts, etc.
        self.db_info_dim = 30
        self.user_acts_dim = 30
        self.prev_turn_dim = 33
        
        # Dynamically set state_dim based on components
        # Note: If components don't add up to 393, we will pad belief_state_dim
        calculated_dim = (slot_offset + self.db_info_dim + 
                         self.user_acts_dim + self.prev_turn_dim)
        
        if calculated_dim < 393:
            # Pad belief state dimension to reach the expected 393 total
            self.belief_state_dim = 300
        else:
            self.belief_state_dim = slot_offset
            
        self.state_dim = 393 # Force to 393 for compatibility with config
    
    def encode_belief_state(self, belief_state: Dict[str, Dict[str, str]]) -> np.ndarray:
        """
        Encode belief state into one-hot vector
        
        Args:
            belief_state: {domain: {slot: value}}
            
        Returns:
            encoded: One-hot encoding of belief state
        """
        encoded = np.zeros(self.belief_state_dim)
        
        for domain, domain_state in belief_state.items():
            if domain not in self.value_maps:
                continue
                
            for slot, value in domain_state.items():
                if slot not in self.value_maps[domain]:
                    continue
                    
                slot_info = self.value_maps[domain][slot]
                if value in slot_info['value_to_idx']:
                    value_idx = slot_info['value_to_idx'][value]
                    encoded_idx = slot_info['offset'] + value_idx
                    encoded[encoded_idx] = 1.0
        
        return encoded
    
    def encode_db_info(self, db_matches: Dict[str, int]) -> np.ndarray:
        """
        Encode database matching information
        
        Args:
            db_matches: {domain: number_of_matches}
            
        Returns:
            encoded: Database information encoding
        """
        encoded = np.zeros(self.db_info_dim)
        
        # Encode number of matches for each domain
        domains = list(self.ontology.keys())
        matches_per_dim = self.db_info_dim // len(domains)
        
        for i, domain in enumerate(domains):
            num_matches = db_matches.get(domain, 0)
            start_idx = i * matches_per_dim
            
            if num_matches == 0:
                # No matches
                encoded[start_idx] = 1.0
            elif num_matches == 1:
                # Single match
                encoded[start_idx + 1] = 1.0
            elif num_matches <= 5:
                # Few matches (2-5)
                encoded[start_idx + 2] = 1.0
            elif num_matches <= 10:
                # Many matches (6-10)
                encoded[start_idx + 3] = 1.0
            else:
                # Too many matches (>10)
                encoded[start_idx + 4] = 1.0
        
        return encoded
    
    def encode_user_actions(self, user_acts: List[Dict[str, Any]]) -> np.ndarray:
        """
        Encode user actions from current turn
        
        Args:
            user_acts: List of user actions
            
        Returns:
            encoded: User actions encoding
        """
        encoded = np.zeros(self.user_acts_dim)
        
        # Simple encoding: count different act types
        act_types = ['inform', 'request', 'confirm', 'deny', 'hello', 'goodbye']
        domains = list(self.ontology.keys())
        
        acts_per_type = len(domains) + 1  # +1 for domain-general acts
        
        for i, act_type in enumerate(act_types):
            for j, domain in enumerate(['general'] + domains):
                idx = i * acts_per_type + j
                count = sum(1 for act in user_acts 
                          if act.get('act') == act_type and 
                          (domain == 'general' or act.get('domain') == domain))
                
                if count > 0:
                    encoded[idx] = min(1.0, count / 3.0)  # Normalize, cap at 1
        
        return encoded
    
    def encode_previous_turn(self, prev_state: Dict[str, Any]) -> np.ndarray:
        """
        Encode information from previous turn
        
        Args:
            prev_state: Previous turn state
            
        Returns:
            encoded: Previous turn information
        """
        encoded = np.zeros(self.prev_turn_dim)
        
        # Encode previous system action
        system_act = prev_state.get('system_action', {})
        if system_act:
            act_type = system_act.get('act', 'unknown')
            domain = system_act.get('domain', 'general')
            slot = system_act.get('slot', '')
            
            # Simple hash-based encoding
            act_hash = hash(f"{act_type}_{domain}_{slot}") % self.prev_turn_dim
            encoded[act_hash] = 1.0
        
        # Encode turn count (normalized)
        turn_count = prev_state.get('turn_count', 0)
        turn_idx = min(int(turn_count / 2), 10)  # Cap at 10
        if turn_idx < self.prev_turn_dim:
            encoded[turn_idx] = 1.0
        
        return encoded
    
    def encode(self, dialogue_state: Dict[str, Any]) -> np.ndarray:
        """
        Encode complete dialogue state to 393-dimensional vector
        
        Args:
            dialogue_state: Complete dialogue state with:
                - belief_state: {domain: {slot: value}}
                - db_matches: {domain: num_matches}
                - user_acts: List of user actions
                - prev_state: Previous turn state
                
        Returns:
            state_vector: 393-dimensional state encoding
        """
        belief_state = dialogue_state.get('belief_state', {})
        db_matches = dialogue_state.get('db_matches', {})
        user_acts = dialogue_state.get('user_acts', [])
        prev_state = dialogue_state.get('prev_state', {})
        
        # Encode different components
        belief_encoded = self.encode_belief_state(belief_state)
        db_encoded = self.encode_db_info(db_matches)
        user_acts_encoded = self.encode_user_actions(user_acts)
        prev_turn_encoded = self.encode_previous_turn(prev_state)
        
        # Concatenate all components
        state_vector = np.concatenate([
            belief_encoded,
            db_encoded,
            user_acts_encoded,
            prev_turn_encoded
        ])
        
        assert state_vector.shape[0] == self.state_dim
        
        return state_vector
    
    def decode(self, state_vector: np.ndarray) -> Dict[str, Any]:
        """
        Decode state vector back to dialogue state (partial information)
        
        Args:
            state_vector: 393-dimensional state vector
            
        Returns:
            dialogue_state: Decoded dialogue state
        """
        dialogue_state = {}
        
        # Decode belief state (simplified)
        belief_state = {}
        current_pos = 0
        
        for domain, domain_info in self.ontology.items():
            belief_state[domain] = {}
            for slot in domain_info['slots']:
                if slot not in self.value_maps[domain]:
                    continue
                    
                slot_info = self.value_maps[domain][slot]
                slot_start = slot_info['offset']
                slot_end = slot_start + slot_info['count']
                
                slot_values = state_vector[slot_start:slot_end]
                if slot_values.sum() > 0:
                    # Get the value with highest activation
                    value_idx = np.argmax(slot_values)
                    if value_idx < len(slot_info['value_to_idx']):
                        # Inverse lookup to get value string
                        idx_to_value = {v: k for k, v in slot_info['value_to_idx'].items()}
                        value = idx_to_value.get(value_idx, 'unknown')
                        belief_state[domain][slot] = value
        
        dialogue_state['belief_state'] = belief_state
        
        return dialogue_state
    
    def get_state_info(self) -> Dict[str, Any]:
        """Get information about state encoding"""
        return {
            'state_dim': self.state_dim,
            'belief_state_dim': self.belief_state_dim,
            'db_info_dim': self.db_info_dim,
            'user_acts_dim': self.user_acts_dim,
            'prev_turn_dim': self.prev_turn_dim,
            'domains': list(self.ontology.keys()),
            'total_slots': sum(len(info['slots']) for info in self.ontology.values())
        }