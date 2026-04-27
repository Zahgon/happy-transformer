import logging
import os
import tempfile
from typing import Union

from datasets import Dataset, DatasetDict,  load_dataset, load_from_disk
import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments
    )

from happytransformer.args import EvalArgs, TrainArgs
from happytransformer.fine_tuning_util import EvalResult, FistStep, ZERO_2_SETTINGS, ZERO_3_SETTINGS

class HappyTransformer():

    def __init__(self, model_type: str, model_name: str, model_class: AutoModel, load_path="", use_auth_token: Union[str, bool] = None, trust_remote_code: bool =False):

        self.logger = self._get_logger()
        self.model_type = model_type
        self.model_name = model_name

        # Sets self.model and self.tokenizer if load_model is True
        if load_path != "":
            self.logger.warning(f"load_path has been deprecated. Provide the load_path to the model_name parameter instead {self.model_name}. load_path will be removed in version 4.0.0. For now, we'll load the model form the load_path provided.")
            self.model_name = load_path

        self.config, self.tokenizer, self.model = self._get_model_components(self.model_name, use_auth_token, trust_remote_code, model_class)

        self.device = self.__get_device()

        self.logger.info("Using device: %s", self.device)

        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.resize_token_embeddings(len(self.tokenizer))

        # Set within the child classes.
        self._data_collator = None
        self._t_data_file_type = None
        self._type = None
        self._pipeline_class = None

        # Loaded in upon first time calling text generation.
        self._pipeline = None

        self._on_device = False

    ######## Children of
    def _tok_function(self, raw_dataset, args: TrainArgs, format: str) -> Dataset:
        pass

    ######## Helper __init__ methods ########

    def _get_model_components(self, model_name_path,  use_auth_token, trust_remote_code, model_class):
        # HappyTextClassification is the only class that overwrites
        # this as we need to specify number of labels.

        pass

    def _get_logger(self) :
        pass


    def __get_device(self):
        pass

    def train(self, input_filepath: str ,  args: TrainArgs, eval_filepath: str = "",):

        pass


    def eval(self, input_filepath, args):
        pass

    def test(self, input_filepath, args):
        pass

    def save(self, path):
        pass

    ######## Data Preprocessing ########
    def _preprocess_data_train(self, input_filepath, eval_filepath, args: TrainArgs):

        pass


    def _preprocess_data_eval(self, input_filepath, args: TrainArgs):
        pass



    def _get_training_args(self, args):
        pass


    def _run_train(self, train_dataset, eval_dataset, args, data_collator):
        """
        :param dataset: a child of torch.utils.data.Dataset
        :param args: a dataclass that contains settings
        :return: None
        """
        pass

    def _run_eval(self, dataset, data_collator, args):
        pass

    def _get_eval_args(self, output_path: str, args: EvalArgs) -> TrainingArguments:
        pass


    def push(self, repo_name, private=True):
        pass

    def _check_file_type(self, file_path):
        pass

    def __get_deepspeed_config(self, args: Union[TrainArgs, EvalArgs], train: bool = True):

        pass

    def _load_pipeline(self):

        pass

