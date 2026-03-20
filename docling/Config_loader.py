import yaml
import os
from pathlib import Path
from typing import Any, Optional
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableStructureOptions
)


class ConfigLoader:
    """Load and manage configuration from YAML file."""
    
    def __init__(self, config_path: str = "./config.yaml"):
        """
        Initialize configuration loader.
        
        Args:
            config_path: Path to the YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
    
    def _load_config(self) -> dict:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get(self, *keys, default=None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            *keys: Configuration keys (e.g., 'database', 'persist_directory')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value
    
    def get_pdf_pipeline_options(self) -> PdfPipelineOptions:
        """
        Get PDF pipeline options from configuration.
        
        Returns:
            PdfPipelineOptions configured from YAML
        """
        pdf_config = self.get('pdf_pipeline', default={})
        
        table_structure_options = TableStructureOptions(
            do_cell_matching=pdf_config.get('table_structure_options', {}).get('do_cell_matching', True)
        )
        
        return PdfPipelineOptions(
            do_ocr=pdf_config.get('do_ocr', True),
            do_table_structure=pdf_config.get('do_table_structure', True),
            table_structure_options=table_structure_options,
            images_scale=pdf_config.get('images_scale', 2.0),
            generate_page_images=pdf_config.get('generate_page_images', False),
            generate_picture_images=pdf_config.get('generate_picture_images', True)
        )
    
    def __repr__(self) -> str:
        return f"ConfigLoader(config_path='{self.config_path}')"


# Global config instance
config = None

def load_config(config_path: str = "./config.yaml") -> ConfigLoader:
    """
    Load global configuration.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        ConfigLoader instance
    """
    global config
    config = ConfigLoader(config_path)
    return config