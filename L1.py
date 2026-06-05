from py_clob_client_v2 import ClobClient
import os
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

client = ClobClient(
    host="https://clob.polymarket.com",
    chain_id=137,  # Polygon mainnet
    key=os.getenv("POLYGON_PRIVATE_KEY"),  # Your Polygon wallet private key
)

# Creates new credentials or derives existing ones
credentials = client.create_or_derive_api_key()

print(credentials)
