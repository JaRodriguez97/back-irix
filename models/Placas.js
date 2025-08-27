const { Schema, model } = require("mongoose");

const PlacaSchema = new Schema(
  {
    placa: { type: String, required: true, unique: true, trim: true },
    tipoVehiculo: {
      type: String,
      enum: ["carro", "moto", "camion"],
      default: "carro",
    },
    metadata: { type: Schema.Types.Mixed },
  },
  {
    versionKey: false,
    strict: true,
    timestamps: true,
  }
);

module.exports = model("Placa", PlacaSchema);
