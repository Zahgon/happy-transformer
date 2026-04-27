import csv
from dataclasses import dataclass
from typing import List, Union

from datasets import Dataset
from transformers import AutoModelForQuestionAnswering, DataCollatorWithPadding, QuestionAnsweringPipeline
from tqdm import tqdm

from happytransformer.adaptors import get_adaptor
from happytransformer.args import QAEvalArgs, QATestArgs, QATrainArgs
from happytransformer.fine_tuning_util import EvalResult
from happytransformer.happy_transformer import HappyTransformer


@dataclass
class QuestionAnsweringResult:
    answer: str
    score: float
    start: int
    end: int


class HappyQuestionAnswering(HappyTransformer):
    def __init__(self, model_type="DISTILBERT",
                 model_name="distilbert-base-cased-distilled-squad",
                 load_path: str = "",
                 use_auth_token: Union[bool, str] = None,
                 trust_remote_code: bool = False
                 ):

        self.adaptor = get_adaptor(model_type)
        model_class = AutoModelForQuestionAnswering

        super().__init__(model_type, model_name, model_class, use_auth_token=use_auth_token, load_path=load_path,
                         trust_remote_code=trust_remote_code)
        self.logger.warning("HappyQuestionAnswering() is deprecated and will be removed in version 4.0.0.")

        self._pipeline_class = QuestionAnsweringPipeline

        self._data_collator = DataCollatorWithPadding(self.tokenizer)

        self._t_data_file_type = ["csv"]

        self._type = "qa"

    def answer_question(self, context: str, question: str, top_k: int = 1) \
            -> List[QuestionAnsweringResult]:

        # loads pipeline if it hasn't been loaded already.
        pass

    def train(self, input_filepath, args: QATrainArgs = QATrainArgs(), eval_filepath: str = ""):
        pass

    def eval(self, input_filepath, args=QAEvalArgs()) -> EvalResult:

        pass

    def test(self, input_filepath, args=QATestArgs()):
        pass

    def _tok_function(self, raw_dataset, args: QATrainArgs, file_type: str) -> Dataset:

        pass

    @staticmethod
    def _get_data(filepath, test_data=False):
        pass
