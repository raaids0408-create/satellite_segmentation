import os
import mysql.connector
from flask import Flask, render_template, request, redirect, url_for, jsonify
from PIL import Image
from model_logic import analyze_satellite_image

# NEW: Import for ESRI World Imagery
try:
    from staticmap import StaticMap
except ImportError:
    print("Warning: staticmap library not found. Run 'pip install staticmap'")

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

# Ensure both folders exist when the app starts
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

def get_db_connection():
    """Establishes connection to the MySQL database."""
    try:
        return mysql.connector.connect(
            host="localhost",
            user="root",
            password="",  
            database="satellite_db"
        )
    except mysql.connector.Error as err:
        print(f"Database Error: {err}")
        return None

# --- HELPER FUNCTION: SHARED ANALYSIS LOGIC ---
def process_analysis(img_filename):
    """
    Handles the heavy lifting: 
    1. Runs the AI model 
    2. Saves results to DB 
    3. Renders the UI
    """
    try:
        mask_filename = 'result_' + img_filename
        img_path = os.path.join(UPLOAD_FOLDER, img_filename)
        mask_path = os.path.join(RESULT_FOLDER, mask_filename)

        # 1. RUN AI ANALYSIS (from model_logic.py)
        stats = analyze_satellite_image(img_path, mask_path)

        # 2. DATABASE LOGGING
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            sql = """INSERT INTO analysis_history 
                     (image_name, urban_percentage, water_percentage, vegetation_percentage, road_percentage, barren_percentage) 
                     VALUES (%s, %s, %s, %s, %s, %s)"""
            
            values = (
                img_filename, 
                float(stats.get('urban', 0)), 
                float(stats.get('water', 0)), 
                float(stats.get('vegetation', 0)), 
                float(stats.get('road', 0)), 
                float(stats.get('barren', 0))
            )
            
            cursor.execute(sql, values)
            conn.commit()
            cursor.close()
            conn.close()

        return render_template('index.html', 
                               img_name=img_filename, 
                               mask_name=mask_filename, 
                               stats=stats) 

    except Exception as e:
        print(f"Process Error: {e}")
        return f"AI Processing Error: {str(e)}"

# --- ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/fetch_coords', methods=['POST'])
def fetch_coords():
    """Fetches a satellite tile from ESRI based on Lat/Lng."""
    try:
        lat = float(request.form.get('lat'))
        lng = float(request.form.get('lng'))
        zoom = int(request.form.get('zoom', 18))

        # Setup StaticMap (256x256 is the standard tile size for this AI model)
        m = StaticMap(256, 256, url_template=ESRI_URL)
        image = m.render(zoom=zoom, center=[lng, lat]) # Note: [longitude, latitude]
        
        img_filename = f"map_{lat}_{lng}.png"
        img_path = os.path.join(UPLOAD_FOLDER, img_filename)
        image.save(img_path)

        return process_analysis(img_filename)

    except Exception as e:
        return f"ESRI Fetch Error: {str(e)}"

@app.route('/predict', methods=['POST'])
def predict():
    """Handles manual file uploads from the user."""
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    if file:
        img_filename = file.filename
        img_path = os.path.join(UPLOAD_FOLDER, img_filename)
        
        try:
            img_pil = Image.open(file)
            # Remove transparency layer if it exists to prevent model shape errors
            if img_pil.mode in ("RGBA", "P"):
                img_pil = img_pil.convert("RGB")
            img_pil.save(img_path)
        except Exception as e:
            return f"Upload Error: {str(e)}"

        return process_analysis(img_filename)

@app.route('/history')
def history():
    conn = get_db_connection()
    if not conn: return "DB Connection Error"
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM analysis_history ORDER BY id DESC")
    history_records = cursor.fetchall()
    conn.close()
    return render_template('history.html', history=history_records)

@app.route('/delete_record/<int:record_id>')
def delete_record(record_id):
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM analysis_history WHERE id = %s", (record_id,))
        conn.commit()
        conn.close()
    return redirect(url_for('history'))

@app.route('/stats')
def stats():
    conn = get_db_connection()
    if not conn: return "DB Connection Error"
    cursor = conn.cursor(dictionary=True)
    
    try:
        query = """
            SELECT 
                COUNT(*) as total_images,
                AVG(urban_percentage) as avg_urban,
                AVG(water_percentage) as avg_water,
                AVG(vegetation_percentage) as avg_veg,
                AVG(road_percentage) as avg_road,
                AVG(barren_percentage) as avg_barren
            FROM analysis_history
        """
        cursor.execute(query)
        stats_data = cursor.fetchone()
        
        cursor.execute("SELECT image_name, urban_percentage, vegetation_percentage FROM analysis_history ORDER BY id DESC LIMIT 5")
        trends = cursor.fetchall()
    except Exception as e:
        print(f"Stats Error: {e}")
        stats_data = None
        trends = []
    finally:
        cursor.close()
        conn.close()

    if not stats_data or stats_data['total_images'] == 0:
        stats_data = {
            'total_images': 0, 'avg_urban': 0, 'avg_water': 0,
            'avg_veg': 0, 'avg_road': 0, 'avg_barren': 0
        }

    return render_template('stats.html', stats=stats_data, trends=trends)

@app.route('/gallery')
def gallery():
    conn = get_db_connection()
    if not conn: return "DB Connection Error"
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT image_name, urban_percentage FROM analysis_history ORDER BY id DESC LIMIT 12")
    records = cursor.fetchall()
    conn.close()
    
    for record in records:
        record['mask_name'] = 'result_' + record['image_name']
        
    return render_template('gallery.html', records=records)

# --- UPDATED COMPARE ROUTE ---
@app.route('/compare', methods=['GET', 'POST'])
def compare():
    conn = get_db_connection()
    if not conn: return "DB Connection Error"
    cursor = conn.cursor(dictionary=True)

    if request.method == 'POST':
        past_stats = None
        present_stats = None

        # Process Past/Baseline Input
        past_id = request.form.get('past_id')
        past_file = request.files.get('past_file')

        if past_id: # Strategy: Archive
            cursor.execute("SELECT * FROM analysis_history WHERE id = %s", (past_id,))
            past_stats = cursor.fetchone()
        elif past_file and past_file.filename != '': # Strategy: Upload
            filename = "compare_past_" + past_file.filename
            path = os.path.join(UPLOAD_FOLDER, filename)
            past_file.save(path)
            # Analyze but don't save to history to keep logs clean
            past_stats = analyze_satellite_image(path, os.path.join(RESULT_FOLDER, "res_" + filename))
            past_stats['image_name'] = filename

        # Process Present/Comparison Input
        present_id = request.form.get('present_id')
        present_file = request.files.get('present_file')

        if present_id: # Strategy: Archive
            cursor.execute("SELECT * FROM analysis_history WHERE id = %s", (present_id,))
            present_stats = cursor.fetchone()
        elif present_file and present_file.filename != '': # Strategy: Upload
            filename = "compare_pres_" + present_file.filename
            path = os.path.join(UPLOAD_FOLDER, filename)
            present_file.save(path)
            present_stats = analyze_satellite_image(path, os.path.join(RESULT_FOLDER, "res_" + filename))
            present_stats['image_name'] = filename

        # Calculate Delta if both sides are ready
        delta_results = None
        if past_stats and present_stats:
            # Map database keys (urban_percentage) or analyze keys (urban)
            get_val = lambda d, k: float(d.get(f"{k}_percentage", d.get(k, 0)))
            
            delta_results = {
                'past_name': past_stats.get('image_name'),
                'present_name': present_stats.get('image_name'),
                'urban_diff': round(get_val(present_stats, 'urban') - get_val(past_stats, 'urban'), 2),
                'veg_diff': round(get_val(present_stats, 'vegetation') - get_val(past_stats, 'vegetation'), 2),
                'water_diff': round(get_val(present_stats, 'water') - get_val(past_stats, 'water'), 2)
            }

        cursor.execute("SELECT id, image_name FROM analysis_history ORDER BY id DESC")
        records = cursor.fetchall()
        conn.close()
        return render_template('compare.html', records=records, delta_results=delta_results)

    # Standard GET request
    cursor.execute("SELECT id, image_name, urban_percentage, vegetation_percentage FROM analysis_history ORDER BY id DESC")
    records = cursor.fetchall()
    conn.close()
    return render_template('compare.html', records=records)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

if __name__ == '__main__':
    # Running on port 5000 with debug enabled for easier troubleshooting
    app.run(debug=True, port=5000)