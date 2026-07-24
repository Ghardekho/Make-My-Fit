from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv
from PIL import Image
import io
import os

load_dotenv()

# 🔑 API Key fetching
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Safety Check: Agar Render par Env Var set na hua ho toh server crash hone se bachana
if not GEMINI_API_KEY:
    print("⚠️ WARNING: GEMINI_API_KEY environment variable missing on Render!")
    client = None
else:
    client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI(redirect_slashes=False)

# 🌐 CORS Setup (Netlify domain integration)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class DietRequest(BaseModel):
    age: int
    weight: float
    height: float
    goal: str
    food_preference: str
    workout_day: str
    available_foods: str
    diet_type: str

@app.get("/")
async def home():
    return {
        "status": "Backend Running Successfully 🚀",
        "message": "MakeMyFit API is live!"
    }          

@app.post("/generate-diet")
async def generate_diet(data: DietRequest):
    try:
        if not client:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on server.")

        prompt = f"""
        You are an expert fitness nutrition coach. Create a highly personalized Indian fitness diet plan.
        
        USER PROFILE:
        - Age: {data.age} years
        - Weight: {data.weight} kg
        - Height: {data.height} cm
        - Fitness Goal: {data.goal}
        - Diet Preference: {data.food_preference}
        - Today's Workout: {data.workout_day}
        - Diet Timing/Type: {data.diet_type}
        - Available Ingredients: {data.available_foods}
        
        TASK:
        Generate a highly targeted meal plan based EXACTLY on these metrics. 
        Mention accurate estimated Calories and Protein targets. Keep it realistic, affordable, and use formatting like bolding and bullet points.
        """
        
        response = client.models.generate_content(
            model='gemini-1.5-flash',
            contents=prompt,
        )
        return {"success": True, "diet_plan": response.text}
    except Exception as e:
        print(f"Error generating diet: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/scan-food")
async def scan_food(
    file: UploadFile = File(...),
    age: int = Form(21),
    weight: float = Form(70.0),
    height: float = Form(175.0),
    goal: str = Form("Muscle Gain"),
    preference: str = Form("Non-Vegetarian")
):
    try:
        if not client:
            return {"success": False, "analysis": "GEMINI_API_KEY is missing in Render Environment Variables."}

        image_bytes = await file.read()
        if not image_bytes:
            return {"success": False, "analysis": "Empty image received."}
            
        # Image open verification
        try:
            image = Image.open(io.BytesIO(image_bytes))
        except Exception:
            return {"success": False, "analysis": "Invalid or corrupted image format uploaded."}

        scanner_prompt = f"""
        You are an advanced AI Food Scanner integrated inside the MakeMyFit app.
        Analyze this food image carefully, keeping the logged-in user's fitness profile in mind.
        
        USER CONTEXT DATA:
        - Current Fitness Goal: {goal}
        - Age: {age} | Weight: {weight} kg | Height: {height} cm
        - Dietary Preference: {preference}
        
        CRITICAL RULES FOR RESPONSE:
        1. 🍽️ Identified Items: Detail what food items are in the image with estimated portion sizes.
        2. 📊 Nutritional Breakdown: Total Calories, Protein, Carbs, Fats.
        3. 🎯 GOAL SUITABILITY VERDICT: Clearly state if this food is SUITABLE or NOT SUITABLE for their goal ({goal}). 
           Explain WHY based on their profile. If it's not suitable, provide a quick adjustment or alternative.
        
        Format the response cleanly with bold markers and emojis.
        """
        
        response = client.models.generate_content(
            model='gemini-1.5-flash',
            contents=[image, scanner_prompt]
        )
        return {"success": True, "analysis": response.text}
    except Exception as e:
        print(f"CRASH ERROR IN BACKEND: {str(e)}")
        return {"success": False, "analysis": f"Error: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
