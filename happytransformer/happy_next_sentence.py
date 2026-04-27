from typing import Union

import torch
from transformers import AutoModelForNextSentencePrediction

from happytransformer.adaptors import get_adaptor
from happytransformer.happy_transformer import HappyTransformer

class HappyNextSentence(HappyTransformer):
    def __init__(self, model_type="BERT",
                 model_name="bert-base-uncased",
                 load_path: str = "",
                 use_auth_token:  Union[bool, str]  = None,
                 trust_remote_code: bool =False
                 ):

        self.adaptor = get_adaptor(model_type)
        model_class = AutoModelForNextSentencePrediction

        super().__init__(model_type, model_name, model_class, use_auth_token=use_auth_token, load_path=load_path, trust_remote_code=trust_remote_code)
        self.logger.warning("HappyNextSentence() is deprecated and will be removed in version 4.0.0.")

        self._pipeline_class = None  # we don't use a pipeline for inference

        self._type = "ns"

    def predict_next_sentence(self, sentence_a: str, sentence_b: str) -> float:

        pass

    def train(self, input_filepath,  args=None,  eval_filepath: str = ""):
        raise NotImplementedError("train() is currently not available")

    def eval(self, input_filepath, args=None):
        raise NotImplementedError("eval() is currently not available")

    def test(self, input_filepath, args=None):
        raise NotImplementedError("test() is currently not available")
