from dataclasses import dataclass
from datasets import Dataset
from typing import List, Optional, Union

from transformers import AutoModelForMaskedLM, DataCollatorForLanguageModeling, FillMaskPipeline

from happytransformer.adaptors import get_adaptor
from happytransformer.args import WPEvalArgs, WPTrainArgs
from happytransformer.fine_tuning_util import EvalResult, tok_text_gen_mlm, csv_tok_text_gen_mlm
from happytransformer.happy_transformer import HappyTransformer


@dataclass
class WordPredictionResult:
    token: str
    score: float

class HappyWordPrediction(HappyTransformer):
    """
    A user facing class for text classification
    """
    def __init__(
            self, model_type: str = "DISTILBERT", model_name: str = "distilbert-base-uncased",
            load_path: str ="", use_auth_token: Union[bool, str] = None, trust_remote_code: bool =False):

        self.adaptor = get_adaptor(model_type)
        model_class = AutoModelForMaskedLM

        super().__init__(model_type, model_name, model_class, load_path=load_path, use_auth_token=use_auth_token, trust_remote_code=trust_remote_code)
        self.logger.warning("HappyWordPrediction() is deprecated and will be removed in version 4.0.0.")

        self._pipeline_class = FillMaskPipeline

        # mlm_probability is modified to the train args value within HappyTransformer._run_eval() and HappyTransformer._run_eval()
        self._data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer,
                                                        mlm_probability=0.1)
        self._t_data_file_type = ["text", "csv"]
        self._type = "wp"

    def predict_mask(self, text: str, targets: Optional[List[str]] = None, top_k: int = 1) -> List[WordPredictionResult]:
        """
        Predict [MASK] tokens in a string.
        targets limit possible guesses if supplied.
        top_k describes number of targets to return*
        *top_k does not apply if targets is supplied
        """
        pass

    def train(self, input_filepath: str,  args: WPTrainArgs =WPTrainArgs(), eval_filepath: str = ""):
        pass

    def eval(self, input_filepath, args: WPEvalArgs = WPEvalArgs()) -> EvalResult:
        pass


    def test(self, input_filepath, args=None):
        pass

    def _tok_function(self, raw_dataset, args: Union[WPTrainArgs, WPEvalArgs], file_type: str) -> Dataset:

        pass