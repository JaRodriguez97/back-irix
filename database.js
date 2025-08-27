const mongoose = require("mongoose");
const { USER_MONGO, PASS_MONGO, MONGO_URI, DB_NAME } = process.env;
const uri = `mongodb+srv://${USER_MONGO}:${PASS_MONGO}@${MONGO_URI}/${DB_NAME}`;

const connectDB = async () => {
  try {
    await mongoose.connect(uri, {
      dbName: process.env.DB_NAME || "placasdb",
    });
    console.log("MongoDB conectado");
  } catch (error) {
    console.error("Error conectando a MongoDB:", error.message);
    process.exit(1);
  }
};

module.exports = { connectDB };
