"""
Configuration management with YAML support.
"""

import yaml
import os
from pathlib import Path


class Config:
    """Configuration loader and manager."""
    
    def __init__(self, config_path=None):
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to config file (default: config.yaml in project root)
        """
        if config_path is None:
            # Look for config.yaml in project root
            config_path = Path(__file__).parent.parent / 'config.yaml'
        
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self):
        """Load YAML config file."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get(self, key, default=None):
        """
        Get config value by dot-notation key.
        
        Args:
            key: Config key (e.g., 'preprocessing.tokenizer_method')
            default: Default value if key not found
            
        Returns:
            Config value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_section(self, section):
        """
        Get entire config section.
        
        Args:
            section: Section name (e.g., 'preprocessing')
            
        Returns:
            Dict of section config
        """
        return self.config.get(section, {})
    
    def update(self, key, value):
        """
        Update config value.
        
        Args:
            key: Config key (dot notation)
            value: New value
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path=None):
        """Save config to file."""
        save_path = path or self.config_path
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    @property
    def paths(self):
        """Get paths section."""
        return self.get_section('paths')
    
    @property
    def preprocessing(self):
        """Get preprocessing section."""
        return self.get_section('preprocessing')
    
    @property
    def phrase_detection(self):
        """Get phrase detection section."""
        return self.get_section('phrase_detection')
    
    @property
    def tfidf(self):
        """Get TF-IDF section."""
        return self.get_section('tfidf')
    
    @property
    def word2vec(self):
        """Get Word2Vec section."""
        return self.get_section('word2vec')
