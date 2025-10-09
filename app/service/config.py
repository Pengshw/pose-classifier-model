import logging
import os
import json

class ConfigGetterService:
    def __init__(self, env:str):
        self.env = env
        self.config = self.load_config(env)

    def load_config(self, env) -> dict:
        config = None

        try:
            CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../config', f'{env}.json')) 
            with open(CONFIG_PATH, "r") as file:
                config = json.load(file)
        except FileNotFoundError:
            logging.error("Error: JSON file not found!")
        except json.JSONDecodeError:
            logging.error("Error: Invalid JSON format!")

        return config
    
    def get(self, key) -> str | None:
        """
        Get a configuration value by key in the order of OS environment, then from config file.
        If the key does not exist, return the None value.
        """
        # Get from OS environment variable
        os_val = os.environ.get(key.upper())
        if os_val is not None:
            return os_val
        
        # Get from config file
        config_val = self._get_nested(self.config, key)
        if config_val is not None:
            return config_val

        
        return  None
    
    def _get_nested(self, data: dict, dotted_key: str):
        """
        Traverse nested dictionary using dotted key (e.g. 'a.b.c')
        """
        keys = dotted_key.split(".")
        for k in keys:
            if isinstance(data, dict) and k in data:
                data = data[k]
            else:
                return None
        return data
    
    def _get_nested_module_attr(self, module, dotted_key: str):
        """
        Traverse nested attributes or dicts in a module using dotted key
        """
        parts = dotted_key.split(".")
        val = module
        for part in parts:
            if isinstance(val, dict):
                val = val.get(part)
            else:
                val = getattr(val, part.upper(), None)
            if val is None:
                return None
        return val


        