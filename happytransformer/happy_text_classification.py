import csv
from typing import Union

from dataclasses import dataclass
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, TextClassificationPipeline

from happytransformer.adaptors import get_adaptor
from happytransformer.args import TCEvalArgs, TCTestArgs, TCTrainArgs
from happytransformer.fine_tuning_util import EvalResult
from happytransformer.happy_transformer import HappyTransformer

@dataclass
class TextClassificationResult:
    label: str
    score: float

class HappyTextClassification(HappyTransformer):
    def __init__(self, model_type="DISTILBERT",
                 model_name="distilbert-base-uncased", num_labels: int = 2, load_path: str = "", use_auth_token: Union[bool, str] = None,  trust_remote_code: bool=False):

        self._num_labels = num_labels
        self.adaptor = get_adaptor(model_type)
        model_class = AutoModelForSequenceClassification

        super().__init__(model_type, model_name, model_class, use_auth_token=use_auth_token, load_path=load_path, trust_remote_code=trust_remote_code)

        self._pipeline_class = TextClassificationPipeline

        self._data_collator = DataCollatorWithPadding(self.tokenizer)
        self._t_data_file_type = ["csv"]
        self._type = "tc"


    def classify_text(self, text: str) -> TextClassificationResult:

        # loads pipeline if it hasn't been loaded already.
        pass

    def train(self, input_filepath: str, args: TCTrainArgs =TCTrainArgs(), eval_filepath: str = ""):
        pass


    def eval(self, input_filepath, args: TCEvalArgs =TCEvalArgs()) -> EvalResult:
        pass


    def test(self, input_filepath, args=TCTestArgs()):
        pass

    def _tok_function(self, raw_dataset, args: TCTrainArgs, file_type: str) -> Dataset:

        pass

    def _get_data(self, filepath, test_data=False):
        pass

    def _get_model_components(self, model_name_path,  use_auth_token, trust_remote_code, model_class):
        # HappyTextClassification is the only class that overwrites
        # this as we need to specify number of labels.
        pass
