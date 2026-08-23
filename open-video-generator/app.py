import gradio as gr
from inference import generate


def create_video(prompt):
    if not prompt.strip():
        raise gr.Error("Enter a video prompt.")
    return generate(prompt, output="outputs/generated.mp4")


with gr.Blocks(title="Open Video Generator") as demo:
    gr.Markdown("# Open Video Generator\nOpen-source text-to-video research demo")
    prompt = gr.Textbox(
        label="Prompt",
        placeholder="A cinematic sunrise over mountains, slow camera movement",
    )
    button = gr.Button("Generate Video")
    output = gr.Video(label="Generated Video")
    button.click(create_video, inputs=prompt, outputs=output)


if __name__ == "__main__":
    demo.launch()
