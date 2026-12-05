import gradio as gr
from huggingface_hub import InferenceClient


# ---------------------------------------------------------------------------
# IMAGE GENERATION FUNCTION
# ---------------------------------------------------------------------------
def generate_image(api_key, prompt, model, provider):

    # Validation
    if not api_key.strip():
        raise gr.Error("Please enter your Hugging Face API Key.")

    if not prompt.strip():
        raise gr.Error("Please enter an image prompt.")

    try:
        # Determine provider argument
        provider_val = None if provider == "Hugging Face (Free Serverless)" else provider

        # Create Hugging Face Inference Client
        if provider_val:
            client = InferenceClient(
                provider=provider_val,
                api_key=api_key
            )
        else:
            client = InferenceClient(
                api_key=api_key
            )

        # Generate Image
        image = client.text_to_image(
            prompt,
            model=model
        )

        return image

    except Exception as e:
        raise gr.Error(f"Image generation failed: {str(e)}")


# ---------------------------------------------------------------------------
# GRADIO USER INTERFACE
# ---------------------------------------------------------------------------
with gr.Blocks(
    title="AI Image Generator"
) as demo:

    gr.Markdown(
        """
        # 🎨 AI Image Generator
        
        Generate images using Hugging Face FLUX.1-dev
        
        Enter your Hugging Face API key and a prompt,
        then click **Generate Image**.
        """
    )

    with gr.Row():

        # ===============================================================
        # LEFT SIDE
        # ===============================================================
        with gr.Column(scale=1):

            api_key_input = gr.Textbox(
                label="Hugging Face API Key",
                placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxxx",
                type="password"
            )

            with gr.Row():
                model_input = gr.Dropdown(
                    label="Model",
                    choices=[
                        "black-forest-labs/FLUX.1-dev",
                        "black-forest-labs/FLUX.1-schnell",
                        "stabilityai/stable-diffusion-3.5-large"
                    ],
                    value="black-forest-labs/FLUX.1-dev"
                )

                provider_input = gr.Dropdown(
                    label="Inference Provider",
                    choices=[
                        "Hugging Face (Free Serverless)",
                        "fal-ai",
                        "replicate",
                        "nebius"
                    ],
                    value="fal-ai"
                )

            gr.Markdown(
                """
                > 💡 **Tip**: If you see a `402 Payment Required` error with `fal-ai`, switch the **Inference Provider** to `Hugging Face (Free Serverless)` and try using `black-forest-labs/FLUX.1-schnell`!
                """
            )

            prompt_input = gr.Textbox(
                label="Prompt",
                lines=8,
                placeholder="""
Example:

Astronaut riding a horse,
cinematic lighting,
ultra realistic,
8k,
highly detailed,
masterpiece
"""
            )

            generate_button = gr.Button(
                value="🚀 Generate Image",
                variant="primary",
                size="lg"
            )

        # ===============================================================
        # RIGHT SIDE
        # ===============================================================
        with gr.Column(scale=1):

            image_output = gr.Image(
                label="Generated Image Preview",
                type="pil",
                height=600
            )

    # ===============================================================
    # BUTTON EVENT
    # ===============================================================
    generate_button.click(
        fn=generate_image,
        inputs=[
            api_key_input,
            prompt_input,
            model_input,
            provider_input
        ],
        outputs=image_output
    )


# ---------------------------------------------------------------------------
# START APPLICATION
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft()
    )
