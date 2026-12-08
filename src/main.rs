#[tokio::main]

async fn main() {
use text_io::read;
use serde::Deserialize;

print!("Du: ");
let input: String = read!("{}\n");


let client = reqwest::Client::new();


let body = serde_json::json!({
    "model": "Qwen4-35B-A3B-UD-Q4_K_M",
    "messages": [
        { "role": "user", "content": input }
        ]
    });
let response = client
    .post("http://127.0.0.1:8080/v1/chat/completions")
    .bearer_auth("DEIN_API_KEY")
    .json(&body)
    .send()
    .await
    .unwrap();


let json: serde_json::Value = response.json().await.unwrap();
let message = &json["choices"][0]["message"];
    let antwort = message["content"].as_str().unwrap();
    let denken = &message["reasoning_content"].as_str().unwrap();

    println!("/n{}", denken);
    println!("/n{}", antwort);




}

