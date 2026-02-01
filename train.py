import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
import os

# Model configuration
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_SEQ_LENGTH = 512


def load_base_model():
    """Load the base model with 4-bit quantization"""

    # Quantization config to save memory
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


def prepare_model_for_lora(model):
    """Add LoRA adapters to the model"""

    # Prepare model for training
    model = prepare_model_for_kbit_training(model)

    # LoRA configuration
    lora_config = LoraConfig(
        r=16,  # Rank - smaller = faster, less memory
        lora_alpha=32,  # Scaling factor
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],  # Which layers to adapt
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Apply LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # Number of training params

    return model


def format_examples(examples):
    """Convert user examples into training format using Qwen's chat template"""

    formatted = []
    for example in examples:
        # Use Qwen's proper chat format
        messages = [
            {"role": "user", "content": "Continue writing in this style."},
            {"role": "assistant", "content": example},
        ]

        formatted.append({"messages": messages})

    return Dataset.from_list(formatted)


def train_model(examples, output_dir="./lora_adapter"):
    """Main training function"""

    print("Loading base model...")
    model, tokenizer = load_base_model()

    print("Preparing LoRA adapters...")
    model = prepare_model_for_lora(model)

    print("Formatting training data...")
    train_dataset = format_examples(examples)

    print("Starting training...")

    # Training configuration
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=3,  # How many times to go through the data, TODO: 3
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        logging_steps=5,
        save_strategy="no",  # Don't save checkpoints during training
        report_to="none",  # Don't log to wandb/tensorboard
        use_cpu=True,  # TODO: move to use GPU
        warmup_steps=1,
        dataset_text_field="text",
        max_length=MAX_SEQ_LENGTH,
        packing=False,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    # Train!
    trainer.train()

    # Save the LoRA adapter
    print(f"Saving adapter to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("Training complete!")
    return output_dir


def load_finetuned_model(adapter_path):
    """Load the fine-tuned model for inference"""
    from peft import PeftModel

    print("Loading base model...")
    model, tokenizer = load_base_model()

    print(f"Loading adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(model, adapter_path)

    return model, tokenizer


def generate_text(model, tokenizer, prompt, max_new_tokens=100):
    """Generate text from the model"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Remove the prompt from the output
    response = generated_text[len(prompt) :].strip()

    return response


# Test function (for local development)
if __name__ == "__main__":
    # Example usage
    test_examples = [
		"Arrr, the seven seas be callin' me name, matey!",
		"Avast ye scallywags, prepare to be boarded by Captain Blackbeard!",
		"Shiver me timbers, that be a fine treasure chest ye found!",
		"Blimey! The Kraken be risin' from the depths!",
		"Hoist the Jolly Roger, we sail at dawn!",
		"Aye, me parrot agrees - rum be the cure for scurvy!",
		"Dead men tell no tales, but this here map speaks volumes!",
		"Walk the plank, ye bilge rat!",
		"Yo ho ho and a bottle of rum for all me crew!",
		"By Davy Jones' locker, we'll find that cursed gold!",
    ]

    # Train
    adapter_path = train_model(test_examples, output_dir="./pirate_adapter")

    # Test inference
    model, tokenizer = load_finetuned_model(adapter_path)
    prompt = "### Instruction:\nWrite in this style.\n\n### Response:\n"
    response = generate_text(model, tokenizer, prompt)
    print(f"\nGenerated text:\n{response}")
